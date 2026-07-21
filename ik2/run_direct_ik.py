"""
ik2/run_direct_ik.py — 直接 IK 规划的在线入口

流程: 加载仿真 → 加载障碍物 → 对每个 TCP 直接 IK 求解+过滤生成候选
      → 全局网格合并 → Viterbi DP → 路径压缩 → FK 校验 → 全套可视化

与 py2/run_online.py 的区别：
  - 去掉离线 iDRM 数据包加载与 iDRM.query()，候选由 ik2.direct_ik 直接 IK 生成；
  - 复用 py2 的 config / 场景配置 / visualization / planner / math_utils。
"""
import os
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation

# ---- 路径注入：复用 py2 模块 ----
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)
_PY2_DIR = os.path.join(_REPO_ROOT, "py2")
for _p in (_REPO_ROOT, _PY2_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config
from rm4d.robots.franka import Franka
from rm4d.robots.simulator import Simulator

from ik2.direct_ik import solve_all_tcps
from online.planner import (
    ViterbiPlanner, compute_advanced_costs,
    global_grid_merge, extract_merge_groups,
    print_path_details,
)
from utils.math_utils import mobile_pose_to_arm_pose
from utils.visualization import (
    plot_viterbi_result, plot_cost_maps,
    plot_grid_score_maps, plot_global_grid_map,
    plot_yaw_sector_score_maps,
)


# =====================================================================================
# 场景配置（与 py2/run_online.py 完全一致，便于对比）
# =====================================================================================
START_BASE_CONFIG = np.array([-1.0, 0.5, 0.0])

TCP_POSES_CONFIG = [
    [-1,  2.0, 0.4, 180,  0,   0],
    # [0.3,  1.0, 0.4, 180,  0,   0],
    # [0.5,  0.8, 0.4, 180, 30,   0],
    # [0.6,  0.6, 0.4, 180,  0,   0],
    # [0.5,  0.0, 0.4, 180, 30,  90],
    # [0.5, -0.8, 0.4, 180, 60, 180],
    # [1.0, -1.0, 0.4, 180, 30, 270],
]

OBSTACLES_CONFIG = [
    {'type': 'box', 'min': [0.2, -0.3, 0.0], 'max': [0.4, 0.3, 0.4], 'label': 'Barrier_Center'},
    {'type': 'box', 'min': [0.7,  0.5, 0.0], 'max': [0.9, 0.9, 0.4], 'label': 'Barrier_Top'},
    {'type': 'box', 'min': [0.7, -0.9, 0.0], 'max': [0.9, -0.5, 0.4], 'label': 'Barrier_Bottom'},
]

# ik2 专属输出目录（避免覆盖 py2 结果）
PIC_DIR = os.path.join(_HERE, "output", "pic")


def _load_obstacles(sim):
    """把 OBSTACLES_CONFIG 的 box 加载进仿真，返回 body id 列表。"""
    obs_ids = []
    bc = sim.bullet_client
    for obs in OBSTACLES_CONFIG:
        if obs.get('type') != 'box':
            continue
        min_p = np.array(obs['min'])
        max_p = np.array(obs['max'])
        size = max_p - min_p
        center = ((min_p + max_p) / 2.0).tolist()
        col = bc.createCollisionShape(bc.GEOM_BOX, halfExtents=size / 2.0)
        vis = bc.createVisualShape(bc.GEOM_BOX, halfExtents=size / 2.0,
                                   rgbaColor=[0.8, 0.2, 0.2, 0.8])
        body_id = bc.createMultiBody(baseMass=0.0,
                                     baseCollisionShapeIndex=col,
                                     baseVisualShapeIndex=vis,
                                     basePosition=center)
        obs_ids.append(body_id)
    return obs_ids


def _run_fk_debug(display_groups, grid_step_data, best_indices):
    """FK 正运动学校验（复用 py2 逻辑，候选已是 IK 解）。"""
    try:
        sim = Simulator(with_gui=False)
        robot = Franka(simulator=sim)

        print("\n" + "=" * 80)
        print("  FK DEBUG: 验证最终部署配置 (锚点坐标)")
        print("=" * 80)
        for gi, g in enumerate(display_groups):
            anchor = g['anchor']
            anchor_quat = g.get('anchor_quat')
            if anchor_quat is None:
                anchor_quat = Rotation.from_euler('z', g.get('anchor_yaw', 0.0)).as_quat()
            arm_anchor, arm_anchor_quat = mobile_pose_to_arm_pose(anchor, anchor_quat, config)
            yaw_deg = np.degrees(g.get('anchor_yaw', Rotation.from_quat(anchor_quat).as_euler('xyz')[2]))
            print(f"  Base {gi}: mobile=({anchor[0]:.3f}, {anchor[1]:.3f}, yaw={yaw_deg:.1f}deg), steps={g['steps']}")

            for si, k in enumerate(g['steps']):
                sim.bullet_client.resetBasePositionAndOrientation(
                    robot.robot_id, arm_anchor, arm_anchor_quat)
                joints_k = grid_step_data[k]['joints'][best_indices[k]]
                ee_pos, ee_quat = robot.forward_kinematics(joints_k)

                tcp = TCP_POSES_CONFIG[k]
                tgt = np.array(tcp[:3])
                err_mm = np.linalg.norm(np.array(ee_pos) - tgt) * 1000

                ee_z = Rotation.from_quat(ee_quat).apply([0, 0, 1])
                tgt_z = Rotation.from_euler('xyz', tcp[3:], degrees=True).apply([0, 0, 1])
                z_err = np.degrees(np.arccos(np.clip(np.dot(ee_z, tgt_z), -1, 1)))

                ok = "✅" if err_mm < 30 and z_err < 5 else "⚠️"
                print(f"    [{k}] pos_err={err_mm:.1f}mm z_err={z_err:.1f}° {ok}")

        robot.remove_from_sim()
        print("=" * 80)
    except Exception as e:
        print(f"  [FK Debug] 跳过: {e}")


def main():
    t_global_start = time.perf_counter()

    print("=" * 70)
    print("  直接 IK 规划流水线 (ik2)")
    print("=" * 70)
    os.makedirs(PIC_DIR, exist_ok=True)

    # === 1. 仿真 + 机器人 + 障碍物 ===
    print("\n--- 阶段 1: 初始化仿真与障碍物 ---")
    sim = Simulator(with_gui=False)
    robot = Franka(simulator=sim)
    obs_ids = _load_obstacles(sim)

    # === 2. 直接 IK 生成候选 ===
    print("\n--- 阶段 2: 直接 IK 候选生成 + 过滤 ---")
    # 并行 worker 数：默认自动（CPU-1，上限 6），可用 IK_WORKERS 环境变量覆盖
    n_workers = int(os.environ.get('IK_WORKERS', 0)) or None
    t_query_0 = time.perf_counter()
    step_data_raw = solve_all_tcps(
        TCP_POSES_CONFIG, OBSTACLES_CONFIG, config, robot, sim, obs_ids,
        n_workers=n_workers)
    t_query = time.perf_counter() - t_query_0
    if step_data_raw is None:
        return

    # === 3. 全局网格合并 ===
    print(f"\n--- 阶段 3: 全局网格合并 (grid_res={config.CLUSTER_GRID_RES}m) ---")
    t_merge_0 = time.perf_counter()
    grid_step_data, grid_info = global_grid_merge(step_data_raw, config)
    t_merge = time.perf_counter() - t_merge_0

    # === 4. Viterbi DP ===
    print(f"\n--- 阶段 4: Viterbi DP (stay_bonus={config.STAY_BONUS}) ---")
    planner = ViterbiPlanner(config)
    t_viterbi_0 = time.perf_counter()
    result = planner.solve(grid_step_data, start_base=START_BASE_CONFIG)
    t_viterbi = time.perf_counter() - t_viterbi_0
    best_path, best_joints, total_cost, dp_table, best_indices, gnorms = result

    # === 5. 路径压缩 ===
    print("\n--- 阶段 5: 路径压缩 (合并组提取) ---")
    groups = extract_merge_groups(grid_step_data, best_indices)

    # === 6. 打印路径详情 ===
    print_path_details(best_path, best_joints, grid_step_data, best_indices,
                       dp_table, gnorms, START_BASE_CONFIG, config.VITERBI_WEIGHTS)

    # === 7. FK 校验 ===
    if config.FK_DEBUG:
        _run_fk_debug(groups, grid_step_data, best_indices)

    t_global_total = time.perf_counter() - t_global_start

    # === 8. 可视化（与 py2 全套一致） ===
    print("\n--- 阶段 8: 可视化 ---")
    t_plot_0 = time.perf_counter()

    plot_viterbi_result(
        best_path, step_data_raw, TCP_POSES_CONFIG, OBSTACLES_CONFIG,
        START_BASE_CONFIG, config.VITERBI_WEIGHTS, groups=groups,
        save_path=os.path.join(PIC_DIR, "1_viterbi_result.png"))

    plot_global_grid_map(
        grid_step_data, grid_info, TCP_POSES_CONFIG, OBSTACLES_CONFIG,
        best_indices=best_indices, groups=groups,
        save_path=os.path.join(PIC_DIR, "2_global_grid_map.png"))

    plot_grid_score_maps(
        grid_step_data, grid_info, TCP_POSES_CONFIG, OBSTACLES_CONFIG,
        best_path=best_path,
        save_path=os.path.join(PIC_DIR, "3_grid_score_maps.png"))

    plot_cost_maps(
        dp_table, grid_step_data, best_path, TCP_POSES_CONFIG, OBSTACLES_CONFIG,
        config.VITERBI_WEIGHTS,
        save_path=os.path.join(PIC_DIR, "4_viterbi_cost_maps.png"))

    plot_yaw_sector_score_maps(
        grid_step_data, grid_info, TCP_POSES_CONFIG, OBSTACLES_CONFIG,
        best_indices=best_indices,
        save_path=os.path.join(PIC_DIR, "6_yaw_sector_score_maps.png"))

    t_plot = time.perf_counter() - t_plot_0

    # === 汇总 ===
    M = len(groups)
    print("\n" + "=" * 70)
    print(f"  直接 IK 规划完成!  总代价: {total_cost:.4f}")
    print(f"  {len(TCP_POSES_CONFIG)} 步 → {grid_info['J']} 格子 → {M} 个 base 位置")
    for gi, g in enumerate(groups):
        print(f"    Base {gi}: steps {g['steps']} → "
              f"({g['anchor'][0]:.3f}, {g['anchor'][1]:.3f}, yaw={np.degrees(g.get('anchor_yaw', 0.0)):.1f}deg)")
    print(f"  结果目录: {PIC_DIR}")
    print("=" * 70)

    print("\n" + "=" * 80)
    print("  [ik2 Profiling] 直接 IK 规划耗时统计")
    print("-" * 80)
    print(f"  2. 直接 IK 候选生成与过滤      : {t_query:.4f} s")
    print(f"  3. 跨 step 全局网格合并         : {t_merge:.4f} s")
    print(f"  4. Viterbi DP 路径最优寻优      : {t_viterbi:.4f} s")
    print(f"  8. 可视化渲染                   : {t_plot:.4f} s")
    print("-" * 80)
    print(f"  ★ 端到端总用时                 : {t_global_total:.4f} s")
    print("=" * 80 + "\n")


if __name__ == '__main__':
    main()
