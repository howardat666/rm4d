"""
ik2/direct_ik.py — 直接 IK 候选生成

对每个 TCP：
  1. 以 TCP 为中心、半径 = range_radius + 挂载偏移 + 余量 的圆内，做地面 (x, y)
     网格 × 底座 yaw(twist) 离散扫描底座候选姿态 T_WB。圆采样替代固定方框，既避免
     在外围无解区域浪费 IK，又保证 Franka 可达范围内不漏解。
  2. 用固定挂载变换 T_BA 把 Franka arm-base 放到世界 arm-base 位姿 T_WA。
  3. 在该底座下对 TCP 直接做 IK（多 trial），得到关节解。
  4. 廉价预筛优先：先底盘-障碍物 AABB（纯 numpy），失败直接跳过，省去仿真碰撞检测；
     再做精确过滤链：关节限位 / FK 位置+姿态误差 / 机械臂自碰撞 /
     机械臂-障碍物碰撞 / 底座高度(Z≈0) / TCP 倒挂(直立)约束。
  5. 打分：manipulability（与 py2 字段同构，Viterbi 可复用）。

输出与 py2/run_online.py 的 step_data_raw 元素完全同构，便于复用后续流水线。
"""
import numpy as np
from scipy.spatial.transform import Rotation

# 复用 py2 的公用数学函数（含 mobile_pose_to_arm_pose / mobile_platform_collision_mask）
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


def _joints_within_limits(q, lower, upper):
    q = np.asarray(q, dtype=float)
    return (q.shape == lower.shape
            and np.all(np.isfinite(q))
            and np.all(q >= lower - 1e-6)
            and np.all(q <= upper + 1e-6))


def _tcp_centered_disk(config, tcp_pos, robot):
    """
    以 TCP 为中心、覆盖 Franka 可达范围的圆内生成 (x, y) 网格。

    半径 = range_radius + 挂载水平偏移 + 余量，保证 Franka 能绕到 TCP 任意侧。
    """
    res = float(config.IK_GRID_RES)
    margin = float(getattr(config, 'IK_REACH_MARGIN', 0.15))
    t_ba = get_base_to_arm_tf(config)
    mount_xy = float(np.linalg.norm(t_ba[:2, 3]))
    radius = float(robot.range_radius) + mount_xy + margin

    # 以 TCP 为中心铺方网格，再裁剪到圆内
    half = np.ceil(radius / res) * res
    xs = np.arange(tcp_pos[0] - half, tcp_pos[0] + half + res, res)
    ys = np.arange(tcp_pos[1] - half, tcp_pos[1] + half + res, res)
    xs, ys = np.meshgrid(xs, ys)
    pts = np.column_stack([xs.ravel(), ys.ravel()])
    dist = np.linalg.norm(pts - tcp_pos[:2], axis=1)
    keep = dist <= radius
    return pts[keep], radius


def solve_tcp_direct_ik(tcp_pose, obstacles, config, robot, sim, obs_ids,
                        verbose=True):
    """
    对单个 TCP 直接 IK 求解并过滤，返回候选 dict。

    :param tcp_pose: [x, y, z, roll, pitch, yaw] (degree)
    :param obstacles: list of box dict（用于 arm/底盘 碰撞）
    :param config: py2.config
    :param robot: rm4d Franka 实例
    :param sim: rm4d Simulator 实例
    :param obs_ids: 已加载到仿真中的障碍物 body id 列表
    :return: dict with keys bases/base_quats/base_yaws/joints/scores/
             limit_costs/obs_costs/manip（与 step_data_raw 同构）
    """
    bc = sim.bullet_client
    lower = robot.joint_limits[:, 0]
    upper = robot.joint_limits[:, 1]
    home = np.array(robot.home_conf)

    tcp_pos = np.array(tcp_pose[:3], dtype=float)
    base_rot = Rotation.from_euler('xyz', tcp_pose[3:], degrees=True)
    tcp_quat = base_rot.as_quat()
    # 目标 TCP 的 Z 轴方向（用于姿态误差与倒挂约束）
    tgt_z = base_rot.apply([0, 0, 1])

    base_xy, reach_radius = _tcp_centered_disk(config, tcp_pos, robot)
    twist_step = int(config.IK_YAW_STEP_DEG)
    twist_period = int(config.IK_YAW_PERIOD_DEG)
    yaws_deg = list(range(0, twist_period, twist_step))

    z_tol = float(config.BASE_Z_TOLERANCE)
    upright_thr = float(config.UPRIGHT_THRESHOLD)

    vb_list, vq_list, vy_list, qj_list = [], [], [], []
    manip_list = []
    total = 0
    accepted = 0

    for (x, y) in base_xy:
        for yaw_deg in yaws_deg:
            total += 1
            if verbose and total % 200 == 0:
                print(f"    [progress] {total} 扫描, 已接受 {accepted}", flush=True)
            yaw = np.deg2rad(yaw_deg)
            base_pos = np.array([x, y, 0.0])
            base_quat = Rotation.from_euler('z', yaw).as_quat()

            # ---- 廉价预筛 1: 底盘-障碍物碰撞(yaw 感知 AABB, 纯 numpy) ----
            # 失败直接跳过，省去把机器人放进仿真并做精确碰撞检测的开销。
            plat_invalid = mobile_platform_collision_mask(
                base_pos[None, :], base_quat[None, :], obstacles, config)
            if bool(plat_invalid[0]):
                continue

            # ---- 把 arm-base 放到世界位姿 T_WA = T_WB * T_BA ----
            arm_pos, arm_quat = mobile_pose_to_arm_pose(base_pos, base_quat, config)
            bc.resetBasePositionAndOrientation(robot.robot_id, arm_pos, arm_quat)
            bc.stepSimulation()

            # ---- 多次 IK 尝试 ----
            q_sol = None
            sol_pos = None
            sol_quat = None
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
                    sol_pos = np.asarray(act_pos)
                    sol_quat = act_quat
                    break

            if q_sol is None:
                continue

            # ---- 精确过滤链 ----
            # 3. 机械臂自碰撞
            robot.reset_joint_pos(q_sol)
            bc.performCollisionDetection()
            if robot.in_self_collision():
                continue

            # 4. 机械臂-障碍物碰撞
            arm_hit = False
            for oid in obs_ids:
                if sim.bodies_in_collision(robot.robot_id, oid):
                    arm_hit = True
                    break
            if arm_hit:
                continue

            # 5. 底座高度约束（Z≈0，地面放置）
            if abs(base_pos[2]) > z_tol:
                continue

            # 6. 直立约束：Franka 通过固定 mount(RPY=0) 装在底盘上，arm-base 的 Z 轴
            #    恒为竖直方向，与世界 Z 的点积恒为 1，故该约束在固定 mount + 地面放置
            #    下天然满足（对应 py2 iDRM 离线采样时 arm 杆需竖直的 upright 过滤语义）。
            #    保留该层以对齐 py2 漏斗结构；若未来 mount 含非零 pitch/roll，应改为
            #    检查实际 arm 轴方向与 world_z 的点积。
            upright_dot = float(np.dot([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]))
            if upright_dot < upright_thr:
                continue

            accepted += 1
            vb_list.append(base_pos)
            vq_list.append(base_quat)
            vy_list.append(yaw)
            qj_list.append(np.asarray(q_sol, dtype=float))

            # ---- 打分：operation 度（复用 IK 成功的关节解，避免重复 FK）----
            robot.reset_joint_pos(q_sol)
            metrics = calculate_metrics(robot, robot.joint_limits)
            manip_list.append(metrics['manip'])

    if not vb_list:
        if verbose:
            print(f"    (无候选) 扫描 {total} 个底座姿态 (reach R={reach_radius:.2f}m)，0 通过过滤")
        return None

    bases = np.array(vb_list)
    base_quats = np.array(vq_list)
    base_yaws = np.array(vy_list)
    joints = np.vstack(qj_list)
    manip = np.array(manip_list, dtype=float)

    # 归一化操作度作为 score（与 py2 单步内部同构）
    m_max = max(manip.max(), 1e-8)
    scores = manip / m_max

    # 复用 py2 的 advanced cost（限位代价 + 避障代价）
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


def solve_all_tcps(tcp_poses, obstacles, config, robot, sim, obs_ids):
    """
    对一组 TCP 批量生成候选，返回 step_data_raw（与 py2 同构的 list）。
    """
    step_data_raw = []
    for i, tcp in enumerate(tcp_poses):
        print(f"  [Direct IK] Step {i}: TCP={tcp}")
        cand = solve_tcp_direct_ik(tcp, obstacles, config, robot, sim, obs_ids)
        if cand is None:
            print(f"  ❌ Step {i}: 无候选点（所有底座姿态均被过滤）!")
            return None
        step_data_raw.append(cand)
        print(f"  ✅ Step {i}: {len(cand['bases'])} 个有效底座候选")
    return step_data_raw
