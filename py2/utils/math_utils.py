"""
py2/utils/math_utils.py — 公用数学函数
从多个原始文件中提取的通用计算工具。

注意: 所有涉及 PyBullet 物理引擎的函数都接受 bullet_client 参数,
      避免在多进程环境下使用全局 p.xxx 导致的 Client ID 冲突。
"""
import numpy as np
from scipy.spatial.transform import Rotation as R


def get_fibonacci_sphere_points(n):
    """
    在单位球面上生成 n 个均匀分布的方向向量 (斐波那契球算法)。
    用于 IK 采样时的末端朝向探测。

    :param n: 采样点数
    :return: (n, 3) 的方向向量数组
    """
    points = []
    phi = np.pi * (3.0 - np.sqrt(5.0))  # 黄金角
    for i in range(n):
        y = 1 - (i / float(n - 1)) * 2
        radius = np.sqrt(max(0, 1 - y * y))
        theta = phi * i
        x = np.cos(theta) * radius
        z = np.sin(theta) * radius
        points.append([x, y, z])
    return np.array(points)


def direction_to_quaternion(direction):
    """
    将一个方向向量转换为四元数。
    以该方向作为 Z 轴，自动构造完整的旋转矩阵。

    :param direction: (3,) 方向向量
    :return: (4,) 四元数 [x, y, z, w]
    """
    z_axis = np.array(direction, dtype=float)
    z_axis /= (np.linalg.norm(z_axis) + 1e-8)
    # 选择参考轴，避免与 z_axis 平行
    ref = np.array([1, 0, 0]) if abs(z_axis[0]) < 0.9 else np.array([0, 1, 0])
    x_axis = np.cross(ref, z_axis)
    x_axis /= (np.linalg.norm(x_axis) + 1e-8)
    y_axis = np.cross(z_axis, x_axis)
    rot_matrix = np.column_stack((x_axis, y_axis, z_axis))
    return R.from_matrix(rot_matrix).as_quat()


def raytrace(start, end, res):
    """
    沿线段 start→end 进行均匀插值采样 (3D Bresenham 近似)。
    用于骨架体素化。

    :param start: (3,) 起点
    :param end: (3,) 终点
    :param res: 体素分辨率
    :return: list of (3,) 插值点
    """
    dist = np.linalg.norm(end - start)
    if dist < 1e-6:
        return [start]
    direction = (end - start) / dist
    step_size = res / 2.0
    steps = int(dist / step_size) + 1
    return [start + direction * (i * step_size) for i in range(steps)]


def calculate_metrics(robot, joint_limits):
    """
    计算机械臂当前构型的三项质量指标。

    :param robot: Franka 机器人对象
    :param joint_limits: (7, 2) 关节极限 [min, max]
    :return: dict 包含 manip, margin, cond
        - manip:  Yoshikawa 操作度 sqrt(det(J*J^T))
        - margin: 关节极限裕度 (归一化最小距离)
        - cond:   逆条件数 (1/condition_number)
    """
    jacobian = robot.get_jacobian()

    # 操作度
    manip = np.sqrt(max(0, np.linalg.det(jacobian @ jacobian.T)))

    # 关节裕度
    q = robot.joint_pos()
    dist_to_min = q - joint_limits[:, 0]
    dist_to_max = joint_limits[:, 1] - q
    min_dist = np.minimum(dist_to_min, dist_to_max)
    limit_margin = np.min(min_dist / (joint_limits[:, 1] - joint_limits[:, 0] + 1e-8))

    # 逆条件数
    u, s, vh = np.linalg.svd(jacobian)
    cond = s[0] / s[-1] if s[-1] > 1e-6 else 1e6
    inv_cond = 1.0 / cond

    return {"manip": float(manip), "margin": float(limit_margin), "cond": float(inv_cond)}


def get_robot_voxels_in_tcp(
        bullet_client, robot_id, res, target_pos, target_quat, link_indices):
    """
    基于 FK 骨架线段的快速体素化 (带半径膨胀)。
    在 TCP 局部坐标系下生成机械臂占据的体素集合。

    关键: 使用 bullet_client 对象而非全局 pybullet 模块,
          避免多进程环境下 Client ID 冲突。

    :param bullet_client: PyBullet BulletClient 实例 (worker_sim.bullet_client)
    :param robot_id: 机器人在仿真中的 body ID
    :param res: 体素分辨率
    :param target_pos: (3,) 目标 TCP 位置
    :param target_quat: (4,) 目标 TCP 四元数
    :return: (M, 3) int16 体素坐标数组
    """
    bc = bullet_client  # 简写

    # Arm-only skeleton. Fixed platform geometry is handled online in frame B.
    base_pos_world, _ = bc.getBasePositionAndOrientation(robot_id)
    pts_world = [np.asarray(base_pos_world, dtype=float)]
    for idx in link_indices:
        state = bc.getLinkState(robot_id, idx)
        pts_world.append(np.asarray(state[4], dtype=float))
    pts_world.append(np.array(target_pos))  # 末端

    # 世界坐标 → TCP 局部坐标 (invertTransform / multiplyTransforms 是纯数学运算)
    inv_t_pos, inv_t_quat = bc.invertTransform(
        [float(target_pos[0]), float(target_pos[1]), float(target_pos[2])],
        [float(target_quat[0]), float(target_quat[1]), float(target_quat[2]), float(target_quat[3])]
    )

    tcp_pts = []
    for pt in pts_world:
        p_tcp, _ = bc.multiplyTransforms(
            inv_t_pos, inv_t_quat,
            [float(pt[0]), float(pt[1]), float(pt[2])], [0, 0, 0, 1]
        )
        tcp_pts.append(np.array(p_tcp))

    # 沿骨架线段插值
    skeleton_points = []
    for i in range(len(tcp_pts) - 1):
        skeleton_points.extend(raytrace(tcp_pts[i], tcp_pts[i + 1], res))

    skeleton_points = np.array(skeleton_points)
    base_voxels = np.floor(skeleton_points / res).astype(np.int16)

    unique_base = np.unique(base_voxels, axis=0)

    # 半径膨胀：3x3x3 邻域扩展
    offsets = np.array([[dx, dy, dz]
                        for dx in [-1, 0, 1]
                        for dy in [-1, 0, 1]
                        for dz in [-1, 0, 1]], dtype=np.int16)

    thick_voxels = (unique_base[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
    return np.unique(thick_voxels, axis=0).astype(np.int16)

# =====================================================================================
# Mobile-base pose helpers for Scheme B
# =====================================================================================
def _tf_from_pos_quat(pos, quat):
    tf = np.eye(4)
    tf[:3, :3] = R.from_quat(quat).as_matrix()
    tf[:3, 3] = np.asarray(pos, dtype=float)
    return tf


def _pos_quat_from_tf(tf):
    return tf[:3, 3].copy(), R.from_matrix(tf[:3, :3]).as_quat()


def get_base_to_arm_tf(config):
    """Fixed transform T_BA from mobile-base frame B to arm-base frame A."""
    tf = np.eye(4)
    tf[:3, :3] = R.from_euler('xyz', config.BASE_TO_ARM_RPY_DEG, degrees=True).as_matrix()
    tf[:3, 3] = np.asarray(config.BASE_TO_ARM_TRANSLATION, dtype=float)
    return tf


def arm_pose_to_mobile_pose(arm_pos, arm_quat, config):
    """Convert an arm-base world pose T_WA to the mobile-base pose T_WB."""
    t_wa = _tf_from_pos_quat(arm_pos, arm_quat)
    t_wb = t_wa @ np.linalg.inv(get_base_to_arm_tf(config))
    return _pos_quat_from_tf(t_wb)


def arm_poses_to_mobile_poses(arm_pos, arm_quat, config, project_to_se2=False):
    """Vectorized conversion from arm-base poses T_WA to mobile poses T_WB."""
    arm_pos = np.asarray(arm_pos, dtype=float)
    arm_quat = np.asarray(arm_quat, dtype=float)
    if len(arm_pos) == 0:
        return np.zeros((0, 3)), np.zeros((0, 4))

    t_ba = get_base_to_arm_tf(config)
    r_wa = R.from_quat(arm_quat).as_matrix()
    r_wb = np.einsum('nij,jk->nik', r_wa, t_ba[:3, :3].T)
    base_pos = arm_pos - np.einsum('nij,j->ni', r_wb, t_ba[:3, 3])

    if project_to_se2:
        yaw = np.arctan2(r_wb[:, 1, 0], r_wb[:, 0, 0])
        base_pos[:, 2] = 0.0
        base_quat = R.from_euler('z', yaw).as_quat()
    else:
        base_quat = R.from_matrix(r_wb).as_quat()
    return base_pos, base_quat


def mobile_pose_to_arm_pose(base_pos, base_quat, config):
    """Convert a mobile-base world pose T_WB to the arm-base world pose T_WA."""
    t_wb = _tf_from_pos_quat(base_pos, base_quat)
    t_wa = t_wb @ get_base_to_arm_tf(config)
    return _pos_quat_from_tf(t_wa)


def mobile_poses_to_arm_poses(base_pos, base_quat, config):
    """Vectorized conversion from mobile-base poses T_WB to arm poses T_WA."""
    base_pos = np.asarray(base_pos, dtype=float)
    base_quat = np.asarray(base_quat, dtype=float)
    if len(base_pos) == 0:
        return np.zeros((0, 3)), np.zeros((0, 4))

    t_ba = get_base_to_arm_tf(config)
    r_wb = R.from_quat(base_quat).as_matrix()
    r_wa = np.einsum('nij,jk->nik', r_wb, t_ba[:3, :3])
    arm_pos = base_pos + np.einsum('nij,j->ni', r_wb, t_ba[:3, 3])
    return arm_pos, R.from_matrix(r_wa).as_quat()


def expand_first_joint_base_yaw(base_pos, base_quat, scores, joints,
                                obstacles, config):
    """Expand the base-yaw/q1 equivalence family for upright arm candidates.

    Increasing mobile-base yaw by delta and decreasing Franka joint 1 by the
    same delta preserves the downstream arm pose. With an offset mount, frame B
    must move around the fixed frame-A position as yaw changes.
    """
    base_pos = np.asarray(base_pos, dtype=float)
    base_quat = np.asarray(base_quat, dtype=float)
    scores = np.asarray(scores, dtype=float)
    joints = np.asarray(joints, dtype=float)
    if len(base_pos) == 0:
        return base_pos, base_quat, scores, joints, {
            'seed_count': 0, 'joint_limit_count': 0,
            'platform_clear_count': 0, 'pose_cell_count': 0,
        }

    mount_rpy = np.asarray(config.BASE_TO_ARM_RPY_DEG, dtype=float)
    if np.any(np.abs(mount_rpy[:2]) > 1e-8):
        raise ValueError(
            "q1/base-yaw expansion requires the arm joint-1 axis to be "
            "parallel to the mobile-base Z axis")

    yaw_step_deg = float(getattr(
        config, 'BASE_YAW_EXPANSION_STEP_DEG', config.YAW_GRID_DEG))
    yaw_values = np.deg2rad(np.arange(
        -180.0 + 0.5 * yaw_step_deg, 180.0, yaw_step_deg))
    mount_yaw = np.deg2rad(mount_rpy[2])
    t_ba = np.asarray(config.BASE_TO_ARM_TRANSLATION, dtype=float)
    arm_pos, _ = mobile_poses_to_arm_poses(base_pos, base_quat, config)
    seed_yaw = R.from_quat(base_quat).as_euler('xyz')[:, 2]

    out_pos, out_quat, out_scores, out_joints = [], [], [], []
    joint_limit_count = 0
    platform_clear_count = 0
    chunk_size = int(getattr(config, 'BASE_YAW_EXPANSION_CHUNK_SIZE', 2048))

    for start in range(0, len(base_pos), chunk_size):
        stop = min(start + chunk_size, len(base_pos))
        count = stop - start
        beta = np.tile(yaw_values, count)
        invariant = np.repeat(seed_yaw[start:stop] + mount_yaw + joints[start:stop, 0],
                              len(yaw_values))
        target_arm_yaw = beta + mount_yaw
        q1_new = angle_diff(invariant, target_arm_yaw)
        q1_valid = ((q1_new >= config.FRANKA_Q_MIN[0])
                    & (q1_new <= config.FRANKA_Q_MAX[0]))
        if not np.any(q1_valid):
            continue

        beta = beta[q1_valid]
        q1_new = q1_new[q1_valid]
        source_index = np.repeat(np.arange(start, stop), len(yaw_values))[q1_valid]
        joint_limit_count += len(beta)

        cos_yaw = np.cos(beta)
        sin_yaw = np.sin(beta)
        rotated_mount = np.column_stack((
            cos_yaw * t_ba[0] - sin_yaw * t_ba[1],
            sin_yaw * t_ba[0] + cos_yaw * t_ba[1],
            np.full(len(beta), t_ba[2]),
        ))
        expanded_pos = arm_pos[source_index] - rotated_mount
        expanded_pos[:, 2] = 0.0
        expanded_quat = R.from_euler('z', beta).as_quat()
        expanded_joints = joints[source_index].copy()
        expanded_joints[:, 0] = q1_new
        expanded_scores = scores[source_index]

        platform_invalid = mobile_platform_collision_mask(
            expanded_pos, expanded_quat, obstacles, config)
        keep = ~platform_invalid
        platform_clear_count += int(np.count_nonzero(keep))
        if np.any(keep):
            out_pos.append(expanded_pos[keep])
            out_quat.append(expanded_quat[keep])
            out_scores.append(expanded_scores[keep])
            out_joints.append(expanded_joints[keep])

    if not out_pos:
        return (np.zeros((0, 3)), np.zeros((0, 4)), np.zeros(0),
                np.zeros((0, joints.shape[1])), {
                    'seed_count': len(base_pos),
                    'joint_limit_count': joint_limit_count,
                    'platform_clear_count': 0,
                    'pose_cell_count': 0,
                })

    expanded_pos = np.vstack(out_pos)
    expanded_quat = np.vstack(out_quat)
    expanded_scores = np.concatenate(out_scores)
    expanded_joints = np.vstack(out_joints)

    grid_res = float(config.CLUSTER_GRID_RES)
    yaw_res = np.deg2rad(float(config.YAW_GRID_DEG))
    expanded_yaw = R.from_quat(expanded_quat).as_euler('xyz')[:, 2]
    ci = np.floor(expanded_pos[:, 0] / grid_res).astype(np.int32)
    cj = np.floor(expanded_pos[:, 1] / grid_res).astype(np.int32)
    cy = np.floor(((expanded_yaw + np.pi) % (2.0 * np.pi)) / yaw_res).astype(np.int16)

    # Keep the highest-scoring configuration per planner pose cell. Break score
    # ties in favor of a smaller absolute q1 for better joint-limit margin.
    order = np.lexsort((
        np.abs(expanded_joints[:, 0]), -expanded_scores, cy, cj, ci))
    sorted_keys = np.column_stack((ci[order], cj[order], cy[order]))
    unique_first = np.ones(len(order), dtype=bool)
    unique_first[1:] = np.any(sorted_keys[1:] != sorted_keys[:-1], axis=1)
    keep_index = order[unique_first]

    return (
        expanded_pos[keep_index], expanded_quat[keep_index],
        expanded_scores[keep_index], expanded_joints[keep_index],
        {
            'seed_count': len(base_pos),
            'joint_limit_count': joint_limit_count,
            'platform_clear_count': platform_clear_count,
            'pose_cell_count': len(keep_index),
        },
    )


def yaw_from_quat(quat):
    """Return yaw in radians from a quaternion using xyz Euler convention."""
    return float(R.from_quat(quat).as_euler('xyz')[2])


def angle_diff(a, b):
    """Smallest signed angular difference a-b in radians."""
    return (a - b + np.pi) % (2.0 * np.pi) - np.pi


def _box_corners(min_p, max_p):
    min_p = np.asarray(min_p, dtype=float)
    max_p = np.asarray(max_p, dtype=float)
    return np.array([[x, y, z]
                     for x in [min_p[0], max_p[0]]
                     for y in [min_p[1], max_p[1]]
                     for z in [min_p[2], max_p[2]]], dtype=float)


def mobile_platform_collision_mask(base_pos, base_quat, obstacles, config):
    """Conservative yaw-aware collision mask for platform boxes.

    Each configured platform box is transformed from mobile-base frame B into
    world frame, converted to a world AABB, and tested against axis-aligned box
    obstacles. The AABB step is conservative for yawed boxes, intentionally
    rejecting a few extra candidates rather than accepting unsafe ones.
    """
    n = len(base_pos)
    invalid = np.zeros(n, dtype=bool)
    if n == 0 or not obstacles:
        return invalid

    boxes = getattr(config, 'MOBILE_BASE_COLLISION_BOXES', [])
    if not boxes:
        return invalid

    obs_boxes = [obs for obs in obstacles if obs.get('type') == 'box']
    if not obs_boxes:
        return invalid

    base_pos = np.asarray(base_pos, dtype=float)
    rotation_matrices = R.from_quat(np.asarray(base_quat)).as_matrix()
    obs_mins = np.asarray([obs['min'] for obs in obs_boxes], dtype=float)
    obs_maxs = np.asarray([obs['max'] for obs in obs_boxes], dtype=float)

    for box in boxes:
        corners_b = _box_corners(box['min'], box['max'])
        corners_w = (
            np.einsum('nij,kj->nki', rotation_matrices, corners_b)
            + base_pos[:, None, :]
        )
        box_mins = corners_w.min(axis=1)
        box_maxs = corners_w.max(axis=1)
        overlaps = (
            np.all(box_mins[:, None, :] <= obs_maxs[None, :, :], axis=2)
            & np.all(box_maxs[:, None, :] >= obs_mins[None, :, :], axis=2)
        )
        invalid |= np.any(overlaps, axis=1)
    return invalid
