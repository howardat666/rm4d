"""
py2/run_online.py — 在线规划入口
流程: 加载 .pkl → iDRM 查询 → 全局网格合并 → Viterbi DP → 路径压缩 → IK 验证 → 可视化
"""
import os, sys
import numpy as np
from scipy.spatial.transform import Rotation

_py2_dir = os.path.dirname(os.path.abspath(__file__))
if _py2_dir not in sys.path:
    sys.path.insert(0, _py2_dir)
_project_root = os.path.dirname(_py2_dir)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import config
from online.idrm import iDRM
from online.planner import (
    ViterbiPlanner, compute_advanced_costs,
    global_grid_merge, extract_merge_groups,
    verify_shared_positions, print_path_details,
)
from utils.math_utils import (
    expand_first_joint_base_yaw,
    mobile_pose_to_arm_pose,
)
from utils.visualization import (
    plot_viterbi_result, plot_cost_maps,
    plot_grid_score_maps, plot_global_grid_map,
    plot_yaw_sector_score_maps,
)


# =====================================================================================
# 场景配置 (硬编码)
# =====================================================================================
START_BASE_CONFIG = np.array([-1.0, 0.5, 0.0])

TCP_POSES_CONFIG = [
    [-1,  2.0, 0.4, 180,  0,   0],
    # [0.3,  1.0, 0.4, 180,  0,   0],
    [0.5,  0.8, 0.4, 180, 30,   0],
    [0.6,  0.6, 0.4, 180,  0,   0],
    [0.5,  0.0, 0.4, 180, 30,  90],
    [0.5, -0.8, 0.4, 180, 60, 180],
    [1.0, -1.0, 0.4, 180, 30, 270],
]

OBSTACLES_CONFIG = [
    {'type': 'box', 'min': [0.2, -0.3, 0.0], 'max': [0.4, 0.3, 0.4], 'label': 'Barrier_Center'},
    {'type': 'box', 'min': [0.7,  0.5, 0.0], 'max': [0.9, 0.9, 0.4], 'label': 'Barrier_Top'},
    {'type': 'box', 'min': [0.7, -0.9, 0.0], 'max': [0.9, -0.5, 0.4], 'label': 'Barrier_Bottom'},
]


def _remove_selected_states(step_data, selected_indices, failed_steps):
    """Blacklist the full q1/yaw symmetry family of each failed state."""
    for step_index in failed_steps:
        state = step_data[step_index]
        remove_index = int(selected_indices[step_index])
        old_count = len(state['bases'])
        failed_arm_shape = state['joints'][remove_index, 1:]
        same_family = np.all(
            np.isclose(state['joints'][:, 1:], failed_arm_shape,
                       rtol=0.0, atol=1e-6), axis=1)
        keep = ~same_family
        print(
            f"    Step {step_index}: blacklist q1/yaw family, "
            f"removed {np.count_nonzero(same_family)} states")
        if not np.any(keep):
            raise RuntimeError(
                f"Exact IK verification exhausted all candidates at step "
                f"{step_index}")
        for key, value in list(state.items()):
            if isinstance(value, np.ndarray) and len(value) == old_count:
                state[key] = value[keep]
            elif key == 'cell_keys':
                state[key] = [item for i, item in enumerate(value) if keep[i]]


def main():
    import time
    t_global_start = time.perf_counter()

    print("=" * 70)
    print("  在线规划流水线")
    print("=" * 70)
    os.makedirs(config.PIC_DIR, exist_ok=True)

    # === 1. 加载离线数据包 ===
    print("\n--- 阶段 1: 加载 iDRM 数据包 ---")
    t_load_0 = time.perf_counter()
    idrm = iDRM(config)
    pkl_path = config.EXPORT_PKL_PATH
    if not os.path.exists(pkl_path):
        print(f"错误: {pkl_path} 不存在，请先运行 run_offline.py")
        return
    idrm.load(pkl_path)
    t_load = time.perf_counter() - t_load_0

    # === 2. iDRM 查询 ===
    print("\n--- 阶段 2: 候选点查询 ---")
    step_data_raw = []
    twist_step = config.TWIST_STEP
    twist_period = config.BASE_SWEEP_PERIOD_DEG
    expand_base_yaw = getattr(config, 'EXPAND_BASE_YAW_FROM_JOINT1', False)

    t_query_0 = time.perf_counter()
    query_count = 0
    query_duration_total = 0.0

    for i, p_cfg in enumerate(TCP_POSES_CONFIG):
        vb_l, vq_l, vs_l, qj_l = [], [], [], []
        base_rot = Rotation.from_euler('xyz', p_cfg[3:], degrees=True)

        for twist in range(0, twist_period, twist_step):
            twist_rot = Rotation.from_euler('z', twist, degrees=True)
            T = np.eye(4)
            T[:3, :3] = (base_rot * twist_rot).as_matrix()
            T[:3, 3] = p_cfg[:3]

            vb, vq, vs, qj, q_dur = idrm.query(
                T, OBSTACLES_CONFIG, debug=False,
                filter_platform=not expand_base_yaw)
            query_duration_total += q_dur
            query_count += 1

            if len(vb) > 0:
                vb_l.append(vb); vq_l.append(vq)
                vs_l.append(vs); qj_l.append(qj)

        if not vb_l:
            print(f"  ❌ Step {i}: 无候选点!"); return

        vb_all = np.vstack(vb_l); vq_all = np.vstack(vq_l)
        vs_all = np.concatenate(vs_l); qj_all = np.vstack(qj_l)

        if expand_base_yaw:
            vb_all, vq_all, vs_all, qj_all, expansion_stats = (
                expand_first_joint_base_yaw(
                    vb_all, vq_all, vs_all, qj_all,
                    OBSTACLES_CONFIG, config))
            print(
                f"    q1/yaw展开: seeds={expansion_stats['seed_count']} -> "
                f"q1限位后={expansion_stats['joint_limit_count']} -> "
                f"平台通过={expansion_stats['platform_clear_count']} -> "
                f"位姿格={expansion_stats['pose_cell_count']}")
            if len(vb_all) == 0:
                print(f"  ❌ Step {i}: q1/yaw展开后无候选点!")
                return

        by_all = Rotation.from_quat(vq_all).as_euler('xyz')[:, 2]
        lc, oc = compute_advanced_costs(vb_all, qj_all, OBSTACLES_CONFIG, config)

        step_data_raw.append({
            'bases': vb_all, 'base_quats': vq_all, 'base_yaws': by_all,
            'joints': qj_all, 'scores': vs_all,
            'limit_costs': lc, 'obs_costs': oc,
        })
        print(f"  ✅ Step {i}: {len(vb_all)} 候选 "
              f"(twist=0..{twist_period}°, step={twist_step}°)")

    t_query = time.perf_counter() - t_query_0

    # === 3. 全局网格合并 ===
    print(f"\n--- 阶段 3: 全局网格合并 (grid_res={config.CLUSTER_GRID_RES}m) ---")
    t_merge_0 = time.perf_counter()
    grid_step_data, grid_info = global_grid_merge(step_data_raw, config)
    t_merge = time.perf_counter() - t_merge_0

    # === 4-7. Viterbi DP + exact verification/replan loop ===
    print(f"\n--- 阶段 4: Viterbi DP (stay_bonus={config.STAY_BONUS}) ---")
    planner = ViterbiPlanner(config)
    verified_groups = None
    verification_succeeded = not config.IK_VERIFY
    t_viterbi = 0.0
    t_verify = 0.0
    max_replans = int(getattr(config, 'MAX_VERIFICATION_REPLANS', 0))
    for attempt in range(max_replans + 1):
        t_viterbi_0 = time.perf_counter()
        result = planner.solve(grid_step_data, start_base=START_BASE_CONFIG)
        t_viterbi += time.perf_counter() - t_viterbi_0
        best_path, best_joints, total_cost, dp_table, best_indices, gnorms = result

        print("\n--- 阶段 5: 路径压缩 (合并组提取) ---")
        groups = extract_merge_groups(grid_step_data, best_indices)
        if not config.IK_VERIFY:
            break

        print(f"\n--- 阶段 7: 共享位置 IK 验证 (尝试 {attempt + 1}) ---")
        t_verify_0 = time.perf_counter()
        verified_groups = verify_shared_positions(
            groups, grid_step_data, best_indices, TCP_POSES_CONFIG,
            config, obstacles=OBSTACLES_CONFIG)
        t_verify += time.perf_counter() - t_verify_0
        failed_steps = sorted({
            step
            for group in verified_groups
            if not group.get('verified', False)
            for step in group['steps']
        })
        if not failed_steps:
            verification_succeeded = True
            break
        if attempt >= max_replans:
            print(f"  ❌ 达到重规划上限，仍失败: steps {failed_steps}")
            break
        print(f"  [Replan] 删除失败状态并重规划: steps {failed_steps}")
        _remove_selected_states(grid_step_data, best_indices, failed_steps)

    if not verification_succeeded:
        raise RuntimeError(
            "No fully verified mobile-base path was found within the "
            f"{max_replans} verification replans")

    # === 6. 打印最终路径详情 ===
    print_path_details(best_path, best_joints, grid_step_data, best_indices,
                       dp_table, gnorms, START_BASE_CONFIG, config.VITERBI_WEIGHTS)

    # 使用验证后的 groups (若有拆分)
    display_groups = verified_groups if verified_groups else groups

    # === 8. FK 验证 (使用最终锚点坐标) ===
    if config.FK_DEBUG:
        _run_fk_debug(display_groups, grid_step_data, best_indices)

    t_global_total = time.perf_counter() - t_global_start

    # === 9. 可视化 ===
    print("\n--- 阶段 9: 可视化 ---")
    t_plot_0 = time.perf_counter()

    # 9a. 最优路径图
    plot_viterbi_result(
        best_path, step_data_raw, TCP_POSES_CONFIG, OBSTACLES_CONFIG,
        START_BASE_CONFIG, config.VITERBI_WEIGHTS, groups=display_groups,
        save_path=os.path.join(config.PIC_DIR, "1_viterbi_result.png"))

    # 9b. 全局合并大表
    plot_global_grid_map(
        grid_step_data, grid_info, TCP_POSES_CONFIG, OBSTACLES_CONFIG,
        best_indices=best_indices, groups=display_groups,
        save_path=os.path.join(config.PIC_DIR, "2_global_grid_map.png"))

    # 9c. 网格化评分地图 (每步子图)
    plot_grid_score_maps(
        grid_step_data, grid_info, TCP_POSES_CONFIG, OBSTACLES_CONFIG,
        best_path=best_path,
        save_path=os.path.join(config.PIC_DIR, "3_grid_score_maps.png"))

    # 9d. 累积代价地图
    plot_cost_maps(
        dp_table, grid_step_data, best_path, TCP_POSES_CONFIG, OBSTACLES_CONFIG,
        config.VITERBI_WEIGHTS,
        save_path=os.path.join(config.PIC_DIR, "4_viterbi_cost_maps.png"))

    # 9e. XY圆形yaw扇区评分图
    plot_yaw_sector_score_maps(
        grid_step_data, grid_info, TCP_POSES_CONFIG, OBSTACLES_CONFIG,
        best_indices=best_indices,
        save_path=os.path.join(config.PIC_DIR, "6_yaw_sector_score_maps.png"))

    t_plot = time.perf_counter() - t_plot_0

    # === 汇总与 Profiling ===
    M = len(display_groups)
    print("\n" + "=" * 70)
    print(f"  在线规划完成!  总代价: {total_cost:.4f}")
    print(f"  {len(TCP_POSES_CONFIG)} 步 → {grid_info['J']} 格子 → {M} 个 base 位置")
    for gi, g in enumerate(display_groups):
        v = ""
        if 'verified' in g:
            v = " ✅" if g['verified'] else " ⚠️"
        print(f"    Base {gi}: steps {g['steps']} → "
              f"({g['anchor'][0]:.3f}, {g['anchor'][1]:.3f}, yaw={np.degrees(g.get('anchor_yaw', 0.0)):.1f}deg){v}")
    print(f"  结果目录: {config.PIC_DIR}")
    print("=" * 70)

    # 结构化 Profiling 表格输出 (剔除可视化渲染)
    print("\n" + "=" * 80)
    print("  [Online Profiling] 在线规划算法纯计算耗时统计表格")
    print("-" * 80)
    print(f"  1. 加载离线 .pkl 数据包         : {t_load:.4f} s")
    print(f"  2. iDRM 候选点在线查询与过滤    : {t_query:.4f} s")
    print(f"     (总查询次数: {query_count} 次，平均单次 query() 耗时: {query_duration_total/max(1, query_count)*1000:.3f} ms)")
    print(f"  3. 跨 step 全局网格合并         : {t_merge:.4f} s")
    print(f"  4. Viterbi DP 路径最优寻优      : {t_viterbi:.4f} s")
    print(f"  5. 共享底座 IK 可达性验证       : {t_verify:.4f} s")
    print("-" * 80)
    print(f"  ★ 算法纯计算环节端到端总用时   : {t_global_total:.4f} s")
    print("=" * 80 + "\n")


def _run_fk_debug(display_groups, grid_step_data, best_indices):
    """FK 正运动学验证 — 使用最终部署配置 (锚点坐标 + 每步自己的朝向)"""
    try:
        from rm4d.robots.franka import Franka
        from rm4d.robots.simulator import Simulator

        print("\n" + "=" * 80)
        print("  FK DEBUG: 验证最终部署配置 (锚点坐标)")
        print("=" * 80)
        sim = Simulator(with_gui=False)
        robot = Franka(simulator=sim)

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

                # 使用验证后的关节角 (阶段7若找到了新解就用新解，否则用原始关节角)
                if 'new_joints' in g:
                    joints_k = g['new_joints'][si]
                else:
                    joints_k = grid_step_data[k]['joints'][best_indices[k]]

                ee_pos, ee_quat = robot.forward_kinematics(joints_k)

                tcp = TCP_POSES_CONFIG[k]
                tgt = np.array(tcp[:3])
                err_mm = np.linalg.norm(np.array(ee_pos) - tgt) * 1000

                ee_z = Rotation.from_quat(ee_quat).apply([0,0,1])
                tgt_z = Rotation.from_euler('xyz', tcp[3:], degrees=True).apply([0,0,1])
                z_err = np.degrees(np.arccos(np.clip(np.dot(ee_z, tgt_z), -1, 1)))

                ok = "✅" if err_mm < 30 and z_err < 5 else "⚠️"
                print(f"    [{k}] pos_err={err_mm:.1f}mm z_err={z_err:.1f}° {ok}")

        robot.remove_from_sim()
        print("=" * 80)
    except Exception as e:
        print(f"  [FK Debug] 跳过: {e}")


if __name__ == '__main__':
    main()
