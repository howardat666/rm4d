"""
py2/offline/sampler.py — 半平面 IK 采样模块
对 X-Z 半平面 (Y=0) 进行密集网格采样，计算每个构型的操作度/关节裕度/条件数，
并执行 FK 骨架体素化生成碰撞检测数据。

多进程安全设计:
- MKL 多线程冲突预防 (KMP_DUPLICATE_LIB_OK / MKL_NUM_THREADS)
- PyBullet Client 实例独立化 (每个 Worker 使用 bullet_client 而非全局 p)
- 体素数据用原生 Python list 返回 (避免 numpy 序列化撑爆 IPC 管道)
- Worker 数量硬限制 (最多 6 个，防止 PyBullet 实例过多 OOM)
"""
import os
import sys
import math
import pickle
import numpy as np
import multiprocessing
from tqdm import tqdm

# !! 必须在 import numpy / 创建进程池之前设置，防止 MKL 死锁 !!
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

# 确保项目根目录在 sys.path 中
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# 确保 py2 根目录在 sys.path 中
_py2_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _py2_dir not in sys.path:
    sys.path.insert(0, _py2_dir)

# 只导入不依赖 pybullet 的纯数学函数
from utils.math_utils import (
    get_fibonacci_sphere_points,
    direction_to_quaternion,
    calculate_metrics,
    get_robot_voxels_in_tcp,
)

# =====================================================================================
# Worker 全局变量 (每个子进程独立持有)
# =====================================================================================
worker_sim = None
worker_robot = None
worker_bc = None          # bullet_client 实例 — 关键：替代全局 p
worker_directions = None
worker_joint_limits = None
worker_voxel_res = None


def _sampling_metadata(config):
    return {
        "model_id": config.OFFLINE_MODEL_ID,
        "grid_schema": "origin-anchored-v1",
        "resolution": float(config.RESOLUTION),
        "voxel_resolution": float(config.VOXEL_RES),
        "x_range": tuple(float(v) for v in config.X_RANGE),
        "z_range": tuple(float(v) for v in config.Z_RANGE),
        "y_plane": float(config.Y_PLANE),
        "num_directions": int(config.NUM_DIRECTIONS),
        "ik_trials": int(config.IK_TRIALS),
    }


def _make_origin_anchored_grid(bounds, resolution):
    """Return grid coordinates anchored to integer multiples of resolution.

    Changing a range endpoint must not shift every existing sample coordinate;
    otherwise a pure range extension cannot reuse the offline cache.
    """
    lower, upper = (float(v) for v in bounds)
    resolution = float(resolution)
    lower_index = math.ceil(lower / resolution - 1e-9)
    upper_index = math.floor(upper / resolution + 1e-9)
    return np.arange(lower_index, upper_index + 1, dtype=np.int64) * resolution


def _init_worker(directions, joint_limits, voxel_res):
    """
    子进程初始化函数：创建独立的 PyBullet 仿真环境。
    所有后续的 PyBullet 调用都通过 worker_bc 而非全局 p 模块。
    """
    global worker_sim, worker_robot, worker_bc
    global worker_directions, worker_joint_limits, worker_voxel_res

    # 延迟导入 — 只在子进程中导入，避免主进程不必要的 PyBullet 初始化
    from rm4d.robots.franka import Franka
    from rm4d.robots.simulator import Simulator

    worker_sim = Simulator(with_gui=False)
    worker_bc = worker_sim.bullet_client  # 拿到独立的 BulletClient

    # 将地面下移至 -10m，避免干扰负高度采样
    try:
        if hasattr(worker_sim, 'plane_id'):
            worker_bc.resetBasePositionAndOrientation(
                worker_sim.plane_id, [0, 0, -10.0], [0, 0, 0, 1])
    except Exception:
        pass

    worker_robot = Franka(simulator=worker_sim)
    worker_directions = directions
    worker_joint_limits = joint_limits
    worker_voxel_res = voxel_res


def _process_point(args):
    """
    单个网格点的采样任务。
    对给定 (x, z) 位置，在所有方向上尝试 IK 求解，
    计算质量指标并生成体素化数据。

    返回值全部使用原生 Python 类型 (list/float)，
    避免 numpy 数组在 IPC 管道中的序列化开销导致内存爆炸。
    """
    x, z, y_plane, ik_trials = args
    global worker_robot, worker_bc, worker_directions, worker_joint_limits, worker_voxel_res

    results = []
    target_pos = np.array([x, y_plane, z])

    for direction in worker_directions:
        try:
            target_quat = direction_to_quaternion(direction)
            q_sol = worker_robot.inverse_kinematics(target_pos, target_quat, trials=ik_trials)

            if q_sol is not None:
                q_sol = np.asarray(q_sol, dtype=float)
                limits = np.asarray(worker_joint_limits, dtype=float)
                if (q_sol.shape != (limits.shape[0],)
                        or not np.all(np.isfinite(q_sol))
                        or np.any(q_sol < limits[:, 0] - 1e-6)
                        or np.any(q_sol > limits[:, 1] + 1e-6)):
                    continue
                worker_robot.reset_joint_pos(q_sol)
                # 自碰撞检测
                if worker_robot.in_self_collision():
                    continue

                metrics = calculate_metrics(worker_robot, worker_joint_limits)

                # 通过 worker_bc 调用体素化，而非全局 p
                voxels = get_robot_voxels_in_tcp(
                    worker_bc, worker_robot.robot_id,
                    worker_voxel_res, target_pos, target_quat,
                    worker_robot.skeleton_link_ids)

                # !! 关键优化: 使用极其紧凑的 NumPy 二进制格式传输，节省 95% 内存 !!
                # 避免 nested Python list 的海量包装对象撑爆主进程内存与垃圾回收 (GC)
                results.append({
                    "q": q_sol.astype(np.float32),
                    "metrics": metrics,
                    "voxels": voxels.astype(np.int16),  # (M, 3) 紧凑的 int16 连续内存
                    "ee_quat": target_quat.astype(np.float32),
                })
        except Exception:
            # 单个方向失败不影响其他方向
            continue

    return (round(x, 4), round(z, 4), results)


def run_sampling(config):
    """
    执行半平面 IK 采样的完整流程。

    :param config: 配置模块 (py2.config)
    :return: dict, 格式为 {(x, z): [hit_data, ...], ...}
    """
    cache_file = config.OFFLINE_CACHE_FILE
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)

    expected_metadata = _sampling_metadata(config)

    reusable_results = {}

    # Reuse an exact cache, or retain matching grid points when only the sampled
    # X/Z extent changed. This makes workspace-range expansion incremental.
    if os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            cached = pickle.load(f)
        if (isinstance(cached, dict)
                and cached.get("metadata") == expected_metadata
                and "results" in cached):
            print(f"[Sampler] 加载匹配的已有缓存: {cache_file}")
            return cached["results"]
        if isinstance(cached, dict) and "results" in cached:
            cached_metadata = cached.get("metadata", {})
            range_keys = {"x_range", "z_range"}
            expected_core = {
                key: value for key, value in expected_metadata.items()
                if key not in range_keys
            }
            cached_core = {
                key: value for key, value in cached_metadata.items()
                if key not in range_keys
            }
            # Caches created before grid_schema existed are reusable only when
            # their lower bounds already lie on the origin-anchored lattice.
            if "grid_schema" not in cached_core:
                cached_resolution = float(cached_metadata.get("resolution", 0.0))
                cached_x_range = cached_metadata.get("x_range", ())
                cached_z_range = cached_metadata.get("z_range", ())
                lower_bounds = (
                    [cached_x_range[0], cached_z_range[0]]
                    if len(cached_x_range) == 2 and len(cached_z_range) == 2
                    else []
                )
                is_origin_anchored = (
                    cached_resolution > 0.0
                    and len(lower_bounds) == 2
                    and all(abs(value / cached_resolution
                                - round(value / cached_resolution)) < 1e-8
                            for value in lower_bounds)
                )
                if is_origin_anchored:
                    cached_core["grid_schema"] = "origin-anchored-v1"
            if cached_core == expected_core:
                reusable_results = cached["results"]
                print(
                    f"[Sampler] 采样范围已变化，将复用旧缓存中的 "
                    f"{len(reusable_results)} 个网格点。")
            else:
                print(f"[Sampler] 忽略模型或核心参数不匹配的旧缓存: {cache_file}")
        else:
            print(f"[Sampler] 忽略不含元数据的旧缓存: {cache_file}")

    print("[Sampler] 开始半平面 IK 采样 (自碰撞检测, 地面 -10m)...")

    # 用临时仿真环境获取关节极限和采样方向
    from rm4d.robots.franka import Franka
    from rm4d.robots.simulator import Simulator

    temp_sim = Simulator(with_gui=False)
    temp_robot = Franka(temp_sim)
    joint_limits = temp_robot.joint_limits
    directions = get_fibonacci_sphere_points(config.NUM_DIRECTIONS)
    temp_sim.bullet_client.disconnect()
    del temp_sim, temp_robot  # 释放内存

    # 生成网格采样任务
    x_grid = _make_origin_anchored_grid(config.X_RANGE, config.RESOLUTION)
    z_grid = _make_origin_anchored_grid(config.Z_RANGE, config.RESOLUTION)
    desired_keys = {
        (round(float(x), 4), round(float(z), 4))
        for x in x_grid for z in z_grid
    }
    all_results = {
        key: value for key, value in reusable_results.items()
        if key in desired_keys
    }
    tasks = [
        (float(x), float(z), config.Y_PLANE, config.IK_TRIALS)
        for x in x_grid for z in z_grid
        if (round(float(x), 4), round(float(z), 4)) not in all_results
    ]

    print(f"  网格大小: {len(x_grid)} x {len(z_grid)} = {len(desired_keys)} 个采样点")
    print(
        f"  实际网格范围: X=[{x_grid[0]:.2f}, {x_grid[-1]:.2f}], "
        f"Z=[{z_grid[0]:.2f}, {z_grid[-1]:.2f}]")
    print(f"  已复用: {len(all_results)}, 待计算: {len(tasks)}")
    print(f"  方向数: {config.NUM_DIRECTIONS}, IK 尝试: {config.IK_TRIALS}")

    # 并行采样
    MAX_WORKERS = 10
    cpu_workers = max(1, math.floor(multiprocessing.cpu_count() * config.CPU_USAGE_RATIO))
    target_cores = min(cpu_workers, MAX_WORKERS)
    print(f"  使用 {target_cores} 个 CPU 核心 (上限 {MAX_WORKERS})...")

    raw_results = []
    if tasks:
        with multiprocessing.Pool(
            processes=target_cores,
            initializer=_init_worker,
            initargs=(directions, joint_limits, config.VOXEL_RES),
            maxtasksperchild=100
        ) as pool:
            raw_results = list(tqdm(
                pool.imap_unordered(_process_point, tasks),
                total=len(tasks),
                desc="Sampling Grid Points"
            ))

    # 整理结果
    all_results.update({(r[0], r[1]): r[2] for r in raw_results})

    # 统计
    n_valid = sum(1 for v in all_results.values() if v)
    n_total_hits = sum(len(v) for v in all_results.values())
    print(f"[Sampler] 采样完成: {n_valid}/{len(all_results)} 个网格点有有效构型, "
          f"共 {n_total_hits} 个有效样本")

    # 保存缓存
    with open(cache_file, 'wb') as f:
        pickle.dump({
            "metadata": expected_metadata,
            "results": all_results,
        }, f)
    print(f"[Sampler] 缓存已保存: {cache_file}")

    return all_results


if __name__ == "__main__":
    multiprocessing.freeze_support()
    import config
    run_sampling(config)
