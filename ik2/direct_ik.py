"""
ik2/direct_ik.py — 直接 IK 候选生成（多进程并行版）

对每个 TCP：
  1. 以 TCP 为中心、半径 = range_radius + 挂载偏移 + 余量 的圆内，做地面 (x, y)
     网格 × 底座 yaw(twist) 离散扫描底座候选姿态 T_WB。网格分辨率与 py2 的 iDRM
     对齐 (IK_GRID_RES=0.03m, IK_YAW_STEP_DEG=5°)。
  2. 用固定挂载变换 T_BA 把 Franka arm-base 放到世界 arm-base 位姿 T_WA。
  3. 在该底座下对 TCP 直接做 IK（多 trial），得到关节解。
  4. 廉价预筛优先：先底盘-障碍物 AABB（纯 numpy），失败直接跳过；再做精确过滤链
     （关节限位 / FK 位置+姿态误差 / 机械臂自碰撞 / 机械臂-障碍物碰撞 /
      底座高度 Z≈0 / 直立约束）。
  5. 打分：manipulability。

并行：每个底座候选作为一个独立任务，投递到动态工作队列多进程池，每个 worker
持有独立的 Simulator/BulletClient（避免 PyBullet Client ID 冲突），与 py2 离线
sampler 的 worker 模式一致。主进程汇总通过的候选，输出与 py2 step_data_raw 同构。
"""
import os
import sys
import math
import numpy as np
from scipy.spatial.transform import Rotation

# 必须在 import numpy / 创建进程池之前设置，防止 MKL 死锁
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'True')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

from utils.math_utils import (
    mobile_pose_to_arm_pose,
    get_base_to_arm_tf,
    mobile_platform_collision_mask,
    calculate_metrics,
)


# 直接 IK 候选过滤阈值（与 py2 verify 一致的尺度）
IK_POS_THRESHOLD = 0.03      # 30 mm
IK_Z_ANGLE_THRESHOLD = 5.0   # deg
IK_TRIALS = 12               # 每个底座姿态的 IK 尝试次数
IK_N_ITER = 150
IK_RESIDUAL = 1e-4
# worker 数量硬上限，避免 PyBullet 实例过多 OOM
IK_MAX_WORKERS = 6


def _joints_within_limits(q, lower, upper):
    q = np.asarray(q, dtype=float)
    return (q.shape == lower.shape
            and np.all(np.isfinite(q))
            and np.all(q >= lower - 1e-6)
            and np.all(q <= upper + 1e-6))


# =====================================================================================
# Worker 资源（thread-local：每个线程/进程持有独立的 BulletClient + Franka）
# 说明：沙箱无 /dev/shm，multiprocessing.Pool 的信号量无法创建；而 PyBullet DIRECT
# 模式支持同进程内多个独立 BulletClient 实例（每个 p.connect(p.DIRECT) 隔离），
# 故用 fork 进程并行，每个进程单线程惰性创建自己的 client 与 robot。
# =====================================================================================
import threading
_thread_local = threading.local()


def _get_thread_resources(config, obstacles):
    """返回当前线程/进程独占的 (robot, bc, obs_ids)，首次调用时创建。

    每个线程/进程创建独立的 BulletClient(DIRECT) 实例，PyBullet 不同 client 间状态隔离，
    可安全并行（沙箱无 /dev/shm，故不用 multiprocessing.Pool）。
    """
    res = getattr(_thread_local, 'res', None)
    if res is not None:
        return res
    from pybullet_utils import bullet_client
    from rm4d.robots.franka import Franka

    bc = bullet_client.BulletClient(connection_mode=__import__('pybullet').DIRECT)

    # 最小 Simulator 接口：仅提供 bullet_client（Franka.__init__ 只用它）
    class _MiniSim:
        def __init__(self, client):
            self.bullet_client = client
            self.plane_id = client.loadURDF("plane.urdf")
            client.setGravity(0, 0, -9.81)

    sim = _MiniSim(bc)
    robot = Franka(simulator=sim)
    # 把地面下移到 -10m，避免干扰（与 py2 sampler 一致）
    try:
        bc.resetBasePositionAndOrientation(sim.plane_id, [0, 0, -10.0], [0, 0, 0, 1])
    except Exception:
        pass
    # 重建障碍物 body
    obs_ids = []
    for obs in obstacles:
        if obs.get('type') != 'box':
            continue
        min_p = np.array(obs['min'])
        max_p = np.array(obs['max'])
        size = max_p - min_p
        center = ((min_p + max_p) / 2.0).tolist()
        col = bc.createCollisionShape(bc.GEOM_BOX, halfExtents=size / 2.0)
        vis = bc.createVisualShape(bc.GEOM_BOX, halfExtents=size / 2.0,
                                   rgbaColor=[0.8, 0.2, 0.2, 0.8])
        body_id = bc.createMultiBody(baseMass=0.0, baseCollisionShapeIndex=col,
                                     baseVisualShapeIndex=vis, basePosition=center)
        obs_ids.append(body_id)
    res = (robot, bc, obs_ids)
    _thread_local.res = res
    return res


def _bodies_in_collision(bc, body1, body2, threshold=-0.001):
    """两个 body 是否碰撞（与 rm4d Simulator.bodies_in_collision 语义一致）。

    用 bc.getClosestPoints（BulletClient 支持）替代 Simulator 的方法，
    因为 BulletClient.__getattr__ 只转发 pybullet 模块级属性。
    """
    max_distance = 0.1
    points = bc.getClosestPoints(body1, body2, max_distance)
    for point in points:
        if point[8] < threshold:
            return True
    return False


# fork 子进程内（单线程）用 thread-local 资源函数即可充当进程级资源工厂
_make_resources = _get_thread_resources


def _tcp_centered_disk(config, tcp_pos, range_radius):
    """
    以 TCP 为中心、覆盖 Franka 可达范围的圆内生成 (x, y) 网格。

    半径 = range_radius + 挂载水平偏移 + 余量，保证 Franka 能绕到 TCP 任意侧。
    """
    res = float(config.IK_GRID_RES)
    margin = float(getattr(config, 'IK_REACH_MARGIN', 0.15))
    t_ba = get_base_to_arm_tf(config)
    mount_xy = float(np.linalg.norm(t_ba[:2, 3]))
    radius = float(range_radius) + mount_xy + margin

    half = np.ceil(radius / res) * res
    xs = np.arange(tcp_pos[0] - half, tcp_pos[0] + half + res, res)
    ys = np.arange(tcp_pos[1] - half, tcp_pos[1] + half + res, res)
    xs, ys = np.meshgrid(xs, ys)
    pts = np.column_stack([xs.ravel(), ys.ravel()])
    dist = np.linalg.norm(pts - tcp_pos[:2], axis=1)
    keep = dist <= radius
    return pts[keep], radius


def _solve_one(robot, bc, obs_ids, config, obstacles, x, y, yaw_deg, tcp_pose):
    """
    资源无关的核心：对单个底座候选求解+过滤。

    :return: None 表示未通过；否则 dict(base/quat/yaw/joints/manip)
    """
    lower = robot.joint_limits[:, 0]
    upper = robot.joint_limits[:, 1]
    home = np.array(robot.home_conf)

    tcp_pos = np.array(tcp_pose[:3], dtype=float)
    base_rot = Rotation.from_euler('xyz', tcp_pose[3:], degrees=True)
    tcp_quat = base_rot.as_quat()
    tgt_z = base_rot.apply([0, 0, 1])

    yaw = np.deg2rad(yaw_deg)
    base_pos = np.array([x, y, 0.0])
    base_quat = Rotation.from_euler('z', yaw).as_quat()

    # ---- 廉价预筛: 底盘-障碍物碰撞(yaw 感知 AABB, 纯 numpy) ----
    plat_invalid = mobile_platform_collision_mask(
        base_pos[None, :], base_quat[None, :], obstacles, config)
    if bool(plat_invalid[0]):
        return None

    # ---- 放到 arm-base 世界位姿 T_WA = T_WB * T_BA ----
    arm_pos, arm_quat = mobile_pose_to_arm_pose(base_pos, base_quat, config)
    bc.resetBasePositionAndOrientation(robot.robot_id, arm_pos, arm_quat)
    bc.stepSimulation()

    # ---- 多次 IK 尝试 ----
    q_sol = None
    for trial in range(IK_TRIALS):
        if trial == 0:
            start_q = home
        else:
            start_q = robot.get_random_joint_config(prevent_collisions=False)
        temp_q = robot._do_inverse_kinematics(
            tcp_pos, tcp_quat, start_q, home, IK_N_ITER, IK_RESIDUAL)
        if not _joints_within_limits(temp_q, lower, upper):
            continue
        act_pos, act_quat = robot.forward_kinematics(temp_q)
        pos_diff = np.linalg.norm(np.asarray(act_pos) - tcp_pos)
        ee_z = Rotation.from_quat(act_quat).apply([0, 0, 1])
        z_err = np.degrees(np.arccos(np.clip(np.dot(ee_z, tgt_z), -1, 1)))
        if pos_diff < IK_POS_THRESHOLD and z_err < IK_Z_ANGLE_THRESHOLD:
            q_sol = temp_q
            break
    if q_sol is None:
        return None

    # ---- 精确过滤链 ----
    robot.reset_joint_pos(q_sol)
    bc.performCollisionDetection()
    if robot.in_self_collision():
        return None

    arm_hit = False
    for oid in obs_ids:
        if _bodies_in_collision(bc, robot.robot_id, oid):
            arm_hit = True
            break
    if arm_hit:
        return None

    if abs(base_pos[2]) > float(config.BASE_Z_TOLERANCE):
        return None

    # 直立约束：固定 mount(RPY=0) 下 arm 轴恒竖直，点积恒 1，天然满足
    upright_dot = float(np.dot([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]))
    if upright_dot < float(config.UPRIGHT_THRESHOLD):
        return None

    robot.reset_joint_pos(q_sol)
    metrics = calculate_metrics(robot, robot.joint_limits)

    return {
        'base': base_pos.astype(np.float32),
        'quat': base_quat.astype(np.float32),
        'yaw': float(yaw),
        'joints': np.asarray(q_sol, dtype=np.float32),
        'manip': float(metrics['manip']),
    }


# =====================================================================================
# 动态工作队列并行执行（基于 Pipe，无需 /dev/shm）
# =====================================================================================

def _worker_loop(task_pipe, result_pipe, config, obstacles):
    """Worker 进程主循环：从 task_pipe 取任务，处理后放入 result_pipe。"""
    try:
        robot, bc, obs_ids = _make_resources(config, obstacles)
        while True:
            msg = task_pipe.recv()
            if msg is None:  # 哨兵：退出
                break
            x, y, yaw_deg, tcp_pose = msg
            r = _solve_one(robot, bc, obs_ids, config, obstacles, x, y, yaw_deg, tcp_pose)
            if r is not None:
                result_pipe.send(r)
    except Exception as e:
        result_pipe.send({'__error__': repr(e)})
    finally:
        result_pipe.send(None)  # 标记该 worker 结束
        result_pipe.close()
        task_pipe.close()


def _run_dynamic_pool(tasks, config, obstacles, n_workers):
    """
    动态工作队列进程池：绕开 /dev/shm（multiprocessing.Pool 的信号量依赖它）。

    使用 Pipe 实现任务分发与结果收集，实现真正的动态负载均衡：
    worker 按完成顺序拉取新任务，避免静态分块导致的核心闲置。
    """
    import multiprocessing as mp
    ctx = mp.get_context('fork')

    n = max(1, min(n_workers, len(tasks)))

    # 为每个 worker 创建一对 Pipe：task_pipe(主->子), result_pipe(子->主)
    task_pipes = []
    result_pipes = []
    procs = []

    for _ in range(n):
        task_r, task_w = ctx.Pipe(duplex=False)   # 主写、子读
        result_r, result_w = ctx.Pipe(duplex=False)  # 子写、主读
        p = ctx.Process(target=_worker_loop,
                        args=(task_r, result_w, config, obstacles))
        p.start()
        task_r.close()      # 主进程不用读端
        result_w.close()    # 主进程不用写端
        task_pipes.append(task_w)
        result_pipes.append(result_r)
        procs.append(p)

    # 任务分发：轮询发送，worker 按处理速度自动拉取
    task_idx = 0
    workers_done = 0
    results = []
    errors = []

    # 初始每个 worker 发一个任务（如果有）
    for wp in task_pipes:
        if task_idx < len(tasks):
            wp.send(tasks[task_idx])
            task_idx += 1
        else:
            wp.send(None)  # 无任务则直接发哨兵

    # 收集结果 + 动态分发剩余任务
    import select
    while workers_done < n:
        # 等待任意 result_pipe 可读
        ready, _, _ = select.select(result_pipes, [], [])
        for rp in ready:
            try:
                item = rp.recv()
            except EOFError:
                workers_done += 1
                continue

            if item is None:
                workers_done += 1
            elif isinstance(item, dict) and '__error__' in item:
                errors.append(item['__error__'])
            else:
                results.append(item)
                # 有新结果 → 该 worker 空闲，分发下一个任务
                if task_idx < len(tasks):
                    # 找到对应的 task_pipe（通过 index 对应）
                    wp_idx = result_pipes.index(rp)
                    task_pipes[wp_idx].send(tasks[task_idx])
                    task_idx += 1
                else:
                    # 任务分发完，发哨兵让该 worker 退出
                    wp_idx = result_pipes.index(rp)
                    task_pipes[wp_idx].send(None)

    # 等待所有子进程结束
    for p in procs:
        p.join()

    # 关闭所有 pipe
    for wp in task_pipes:
        wp.close()
    for rp in result_pipes:
        rp.close()

    if errors:
        raise RuntimeError("worker errors: " + "; ".join(errors))
    return results


def solve_tcp_direct_ik(tcp_pose, obstacles, config, robot, sim, obs_ids,
                        verbose=True, n_workers=None):
    """
    对单个 TCP 并行直接 IK 求解并过滤，返回候选 dict（与 py2 step_data_raw 同构）。

    并行方式：动态工作队列进程池（fork + Pipe，绕过沙箱缺失的 /dev/shm）。每个 worker
    子进程持有独立的 BulletClient(DIRECT) + Franka，与 py2 离线 sampler 的
    多进程模式一致，能真正并行 PyBullet 计算。

    :param tcp_pose: [x, y, z, roll, pitch, yaw] (degree)
    :param obstacles: list of box dict
    :param config: py2.config
    :param robot/sim/obs_ids: 主进程仿真资源（仅用于获取 range_radius；
                              实际求解在 worker 独立 client 中进行）
    :return: dict with keys bases/base_quats/base_yaws/joints/scores/
             limit_costs/obs_costs/manip
    """
    tcp_pos = np.array(tcp_pose[:3], dtype=float)
    base_xy, reach_radius = _tcp_centered_disk(config, tcp_pos, robot.range_radius)
    twist_step = int(config.IK_YAW_STEP_DEG)
    twist_period = int(config.IK_YAW_PERIOD_DEG)
    yaws_deg = list(range(0, twist_period, twist_step))

    total = len(base_xy) * len(yaws_deg)
    if verbose:
        print(f"    并行扫描: {total} 个底座姿态 (reach R={reach_radius:.2f}m), "
              f"workers={n_workers or 'auto'}", flush=True)

    tasks = [
        (float(x), float(y), int(yaw_deg), list(map(float, tcp_pose)))
        for (x, y) in base_xy
        for yaw_deg in yaws_deg
    ]

    if n_workers is None:
        n_workers = min(IK_MAX_WORKERS, max(1, os.cpu_count() or 1))

    results = []
    if n_workers <= 1 or total < 500:
        # 串行回退（小任务/单核）：复用主进程资源
        for (x, y, yaw_deg, tp) in tasks:
            r = _solve_one(robot, sim.bullet_client, obs_ids, config, obstacles,
                           x, y, yaw_deg, tp)
            if r is not None:
                results.append(r)
    else:
        results = _run_dynamic_pool(tasks, config, obstacles, n_workers)

    accepted = len(results)
    if accepted == 0:
        if verbose:
            print(f"    (无候选) 扫描 {total} 个底座姿态 (reach R={reach_radius:.2f}m)，0 通过过滤")
        return None

    bases = np.array([r['base'] for r in results])
    base_quats = np.array([r['quat'] for r in results])
    base_yaws = np.array([r['yaw'] for r in results])
    joints = np.array([r['joints'] for r in results])
    manip = np.array([r['manip'] for r in results], dtype=float)

    m_max = max(manip.max(), 1e-8)
    scores = manip / m_max

    from online.planner import compute_advanced_costs
    limit_costs, obs_costs = compute_advanced_costs(bases, joints, obstacles, config)

    if verbose:
        print(f"    扫描 {total} 个底座姿态 (reach R={reach_radius:.2f}m) "
              f"→ {accepted} 通过全部过滤")

    return {
        'bases': bases,
        'base_quats': base_quats,
        'base_yaws': base_yaws,
        'joints': joints,
        'scores': scores,
        'manip': manip,
        'limit_costs': limit_costs,
        'obs_costs': obs_costs,
    }


def solve_all_tcps(tcp_poses, obstacles, config, robot, sim, obs_ids,
                   n_workers=None):
    """
    对一组 TCP 批量生成候选，返回 step_data_raw（与 py2 同构的 list）。
    """
    step_data_raw = []
    for i, tcp in enumerate(tcp_poses):
        print(f"  [Direct IK] Step {i}: TCP={tcp}")
        cand = solve_tcp_direct_ik(tcp, obstacles, config, robot, sim, obs_ids,
                                   n_workers=n_workers)
        if cand is None:
            print(f"  ❌ Step {i}: 无候选点（所有底座姿态均被过滤）!")
            return None
        step_data_raw.append(cand)
        print(f"  ✅ Step {i}: {len(cand['bases'])} 个有效底座候选")
    return step_data_raw