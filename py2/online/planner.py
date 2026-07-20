"""
py2/online/planner.py — 全局网格合并 + Viterbi DP + 轨迹压缩
算法流程:
  1. 跨 step 全局网格合并: K 候选 → J 格子 (per-step 最优)
  2. Viterbi DP (同格子奖励): J 格子 → N 选择
  3. 路径压缩: N 选择 → M 个不同 base (M ≤ N)
  4. IK 验证: 对共享位置做可达性检验
"""
import os, sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from utils.math_utils import yaw_from_quat, angle_diff, mobile_pose_to_arm_pose

_py2_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _py2_dir not in sys.path:
    sys.path.insert(0, _py2_dir)


# =====================================================================================
# 代价计算
# =====================================================================================
def compute_advanced_costs(bases, joints, obstacles, config):
    """关节极限代价 + AABB 避障代价"""
    q_min, q_max = config.FRANKA_Q_MIN, config.FRANKA_Q_MAX
    eps = 0.05
    limit_costs = np.sum(1.0/(joints - q_min + eps) + 1.0/(q_max - joints + eps), axis=1)

    obs_costs = np.zeros(len(bases))
    for obs in obstacles:
        dx = np.maximum(0, np.maximum(obs['min'][0] - bases[:,0], bases[:,0] - obs['max'][0]))
        dy = np.maximum(0, np.maximum(obs['min'][1] - bases[:,1], bases[:,1] - obs['max'][1]))
        dist = np.maximum(0.0, np.sqrt(dx**2 + dy**2) - 0.3)
        obs_costs += np.exp(-5.0 * dist)
    return limit_costs, obs_costs


# =====================================================================================
# 1. 全局网格合并 (跨 step)
# =====================================================================================
def global_grid_merge(step_data_raw, config):
    """
    Project all candidates into a shared (x, y, yaw) grid. Each cell keeps the
    best-scoring candidate per step, so Viterbi optimizes true mobile-base pose
    states rather than only planar positions.
    """
    grid_res = config.CLUSTER_GRID_RES
    yaw_res = np.radians(getattr(config, 'YAW_GRID_DEG', 10.0))
    n_steps = len(step_data_raw)

    grid_cells = {}
    for k, sd in enumerate(step_data_raw):
        bases_2d = sd['bases'][:, :2]
        yaws = sd.get('base_yaws')
        if yaws is None:
            yaws = np.array([yaw_from_quat(q) for q in sd['base_quats']])

        for idx in range(len(bases_2d)):
            ci = int(np.floor(bases_2d[idx, 0] / grid_res))
            cj = int(np.floor(bases_2d[idx, 1] / grid_res))
            cy = int(np.floor(((yaws[idx] + np.pi) % (2.0 * np.pi)) / yaw_res))
            key = (ci, cj, cy)
            if key not in grid_cells:
                grid_cells[key] = {}
            sc = sd['scores'][idx]
            if k not in grid_cells[key] or sc > grid_cells[key][k]['score']:
                grid_cells[key][k] = {
                    'base': sd['bases'][idx],
                    'base_quat': sd['base_quats'][idx],
                    'base_yaw': yaws[idx],
                    'joints': sd['joints'][idx],
                    'score': sc,
                    'limit_cost': sd['limit_costs'][idx],
                    'obs_cost': sd['obs_costs'][idx],
                }

    grid_step_data = []
    for k in range(n_steps):
        keys, bases, quats, yaws, joints, scores, lcs, ocs = [], [], [], [], [], [], [], []
        for ck, sd_map in grid_cells.items():
            if k in sd_map:
                c = sd_map[k]
                keys.append(ck)
                bases.append(c['base']); quats.append(c['base_quat']); yaws.append(c['base_yaw'])
                joints.append(c['joints']); scores.append(c['score'])
                lcs.append(c['limit_cost']); ocs.append(c['obs_cost'])
        grid_step_data.append({
            'cell_keys': keys,
            'bases': np.array(bases), 'base_quats': np.array(quats),
            'base_yaws': np.array(yaws),
            'joints': np.array(joints), 'scores': np.array(scores),
            'limit_costs': np.array(lcs), 'obs_costs': np.array(ocs),
        })

    K = sum(len(sd['bases']) for sd in step_data_raw)
    J = len(grid_cells)
    multi = sum(1 for v in grid_cells.values() if len(v) > 1)
    per_step = [len(gsd['bases']) for gsd in grid_step_data]

    print(f"  Global pose-grid merge: {K} candidates -> {J} (x,y,yaw) cells (shared: {multi})")
    for k in range(n_steps):
        print(f"    Step {k}: {len(step_data_raw[k]['bases'])} -> {per_step[k]} pose cells")

    grid_info = {'K': K, 'J': J, 'multi_step': multi, 'grid_res': grid_res,
                 'yaw_grid_deg': getattr(config, 'YAW_GRID_DEG', 10.0)}
    return grid_step_data, grid_info


# =====================================================================================
# 2. Viterbi DP (含同格子奖励)
# =====================================================================================
def compute_pairwise_distances(pb, cb):
    """
    使用代数展开式 ||x - y||^2 = ||x||^2 + ||y||^2 - 2xy^T 高效计算两两平方欧氏距离
    """
    bd_sq = np.sum(pb**2, axis=1, keepdims=True) + np.sum(cb**2, axis=1) - 2.0 * np.dot(pb, cb.T)
    return np.maximum(0.0, bd_sq)


class ViterbiPlanner:
    def __init__(self, config):
        self.config = config
        self.w = config.VITERBI_WEIGHTS
        self.chunk = config.CHUNK_SIZE
        self.stay_bonus = config.STAY_BONUS
        self.yaw_weight = getattr(config, 'YAW_COST_WEIGHT', 0.25)

    def _nf(self, data, lo, hi):
        return (data - lo) / (hi - lo) if hi > lo else np.zeros_like(data)

    def _solve_sparse(self, step_data, start_base=None):
        """Neighbor-graph DP for yaw-expanded state sets.

        Full pairwise transitions are quadratic and become impractical after
        q1/yaw expansion. This branch preserves all states but connects each
        current state only to nearby previous poses, including an exact shared
        pose-cell edge whenever one exists.
        """
        n = len(step_data)
        w = self.w
        neighbors_k = int(getattr(self.config, 'SPARSE_VITERBI_NEIGHBORS', 64))
        yaw_scale = float(getattr(self.config, 'SPARSE_VITERBI_YAW_SCALE_M', 0.30))

        all_scores = np.concatenate([s['scores'] for s in step_data])
        all_limits = np.concatenate([s['limit_costs'] for s in step_data])
        all_obs = np.concatenate([s['obs_costs'] for s in step_data])
        all_bases = np.vstack([s['bases'][:, :2] for s in step_data])
        all_joints = np.vstack([s['joints'] for s in step_data])
        gS = (all_scores.min(), all_scores.max())
        gL = (all_limits.min(), all_limits.max())
        gO = (all_obs.min(), all_obs.max())
        xy_span = all_bases.max(axis=0) - all_bases.min(axis=0)
        gBD = (0.0, max(float(np.linalg.norm(xy_span)), 1e-9))
        gJD = (0.0, max(float(np.sum(
            all_joints.max(axis=0) - all_joints.min(axis=0))), 1e-9))
        gYD = (0.0, np.pi)

        print(
            f"  [Sparse DP] states={[len(s['bases']) for s in step_data]}, "
            f"neighbors={neighbors_k}, yaw_scale={yaw_scale:.2f}m")
        print(
            f"  [Norm] BD:[{gBD[0]:.3f},{gBD[1]:.3f}] "
            f"Yaw:[0.0,180.0] JD:[{gJD[0]:.3f},{gJD[1]:.3f}] "
            f"S:[{gS[0]:.4f},{gS[1]:.4f}] "
            f"L:[{gL[0]:.2f},{gL[1]:.2f}] O:[{gO[0]:.4f},{gO[1]:.4f}]")

        def pose_features(sd):
            yaw = sd['base_yaws']
            return np.column_stack((
                sd['bases'][:, 0], sd['bases'][:, 1],
                yaw_scale * np.cos(yaw), yaw_scale * np.sin(yaw)))

        def node_cost(sd):
            return (-w['beta'] * self._nf(sd['scores'], *gS)
                    + w['gamma'] * self._nf(sd['limit_costs'], *gL)
                    + w['delta'] * self._nf(sd['obs_costs'], *gO))

        dp, par = [], []
        first_cost = node_cost(step_data[0])
        if start_base is not None:
            start_xy = np.asarray(start_base[:2])
            start_yaw = start_base[2] if len(start_base) >= 3 else 0.0
            start_dist = np.linalg.norm(
                step_data[0]['bases'][:, :2] - start_xy, axis=1)
            start_yaw_dist = np.abs(angle_diff(
                step_data[0]['base_yaws'], start_yaw))
            first_cost = (first_cost
                          + w['alpha'] * self._nf(start_dist, *gBD)
                          + self.yaw_weight * self._nf(start_yaw_dist, *gYD))
        dp.append(first_cost)
        par.append(np.full(len(first_cost), -1, dtype=np.int32))

        for step_index in range(1, n):
            previous = step_data[step_index - 1]
            current = step_data[step_index]
            prev_features = pose_features(previous)
            curr_features = pose_features(current)
            k_query = min(neighbors_k, len(prev_features))
            neighbor_index = cKDTree(prev_features).query(
                curr_features, k=k_query, workers=-1)[1]
            if k_query == 1:
                neighbor_index = neighbor_index[:, None]
            neighbor_index = np.asarray(neighbor_index, dtype=np.int32)

            prev_keys = np.asarray(previous.get('cell_keys', []), dtype=np.int32)
            curr_keys = np.asarray(current.get('cell_keys', []), dtype=np.int32)
            if len(prev_keys) and len(curr_keys):
                prev_key_to_index = {tuple(key): i for i, key in enumerate(prev_keys)}
                for current_index, key in enumerate(curr_keys):
                    shared_index = prev_key_to_index.get(tuple(key))
                    if (shared_index is not None
                            and shared_index not in neighbor_index[current_index]):
                        neighbor_index[current_index, -1] = shared_index

            min_acc = np.full(len(curr_features), np.inf)
            best_parent = np.zeros(len(curr_features), dtype=np.int32)
            for start in range(0, len(curr_features), self.chunk):
                stop = min(start + self.chunk, len(curr_features))
                ni = neighbor_index[start:stop]
                current_bases = current['bases'][start:stop, :2]
                current_yaws = current['base_yaws'][start:stop]
                current_joints = current['joints'][start:stop]

                bd = np.linalg.norm(
                    previous['bases'][ni, :2] - current_bases[:, None, :], axis=2)
                yd = np.abs(angle_diff(
                    previous['base_yaws'][ni], current_yaws[:, None]))
                jd = np.sum(np.abs(
                    previous['joints'][ni] - current_joints[:, None, :]), axis=2)
                transition = (
                    w['alpha'] * self._nf(bd, *gBD)
                    + w['eta'] * self._nf(jd, *gJD)
                    + self.yaw_weight * self._nf(yd, *gYD))

                if len(prev_keys) and len(curr_keys) and self.stay_bonus > 0:
                    same_pose = np.all(
                        prev_keys[ni] == curr_keys[start:stop, None, :], axis=2)
                    transition[same_pose] -= self.stay_bonus

                accumulated = transition + dp[-1][ni]
                local_parent = np.argmin(accumulated, axis=1)
                rows = np.arange(stop - start)
                min_acc[start:stop] = accumulated[rows, local_parent]
                best_parent[start:stop] = ni[rows, local_parent]

            dp.append(min_acc + node_cost(current))
            par.append(best_parent)

        indices = np.zeros(n, dtype=np.int32)
        indices[-1] = int(np.argmin(dp[-1]))
        for step_index in range(n - 1, 0, -1):
            indices[step_index - 1] = par[step_index][indices[step_index]]

        path = np.array([
            step_data[k]['bases'][indices[k]] for k in range(n)])
        joints = np.array([
            step_data[k]['joints'][indices[k]] for k in range(n)])
        norms = {'bd': gBD, 'jd': gJD, 'yaw': gYD,
                 'm': gS, 'l': gL, 'o': gO}
        return path, joints, dp[-1][indices[-1]], dp, indices, norms

    def solve(self, step_data, start_base=None):
        n = len(step_data)
        if n == 0:
            return None, None, 0, [], [], {}

        sparse_threshold = int(getattr(
            self.config, 'SPARSE_VITERBI_THRESHOLD', 3000))
        if max(len(sd['bases']) for sd in step_data) > sparse_threshold:
            return self._solve_sparse(step_data, start_base)

        aS = np.concatenate([s['scores'] for s in step_data])
        aL = np.concatenate([s['limit_costs'] for s in step_data])
        aO = np.concatenate([s['obs_costs'] for s in step_data])
        gS = (aS.min(), aS.max()); gL = (aL.min(), aL.max()); gO = (aO.min(), aO.max())

        cached_bd_sq = []
        cached_jd = []
        cached_yd = []

        if start_base is not None:
            start_xy = start_base[:2]
            start_yaw = start_base[2] if len(start_base) >= 3 else 0.0
            d0_sq = np.sum((step_data[0]['bases'][:, :2] - start_xy)**2, axis=1)
            yd0 = np.abs(angle_diff(step_data[0]['base_yaws'], start_yaw))
            gBD_sq = [d0_sq.min(), d0_sq.max()]
            gYD = [yd0.min(), yd0.max()]
            gJD = [0.0, 0.0]
        else:
            gBD_sq = [np.inf, -np.inf]
            gYD = [np.inf, -np.inf]
            gJD = [np.inf, -np.inf]

        for k in range(1, n):
            pb, pq, py = step_data[k-1]['bases'][:, :2], step_data[k-1]['joints'], step_data[k-1]['base_yaws']
            cb, cq, cy = step_data[k]['bases'][:, :2], step_data[k]['joints'], step_data[k]['base_yaws']

            bd_sq = compute_pairwise_distances(pb, cb)
            jd = np.sum(np.abs(pq[:, None, :] - cq[None, :, :]), axis=2)
            yd = np.abs(angle_diff(py[:, None], cy[None, :]))

            gBD_sq = [min(gBD_sq[0], bd_sq.min()), max(gBD_sq[1], bd_sq.max())]
            gJD = [min(gJD[0], jd.min()), max(gJD[1], jd.max())]
            gYD = [min(gYD[0], yd.min()), max(gYD[1], yd.max())]

            cached_bd_sq.append(bd_sq)
            cached_jd.append(jd)
            cached_yd.append(yd)

        gBD = (0.0, 1.0) if gBD_sq[0] == np.inf else (np.sqrt(gBD_sq[0]), np.sqrt(gBD_sq[1]))
        gJD = (0.0, 1.0) if gJD[0] == np.inf else (gJD[0], gJD[1])
        gYD = (0.0, 1.0) if gYD[0] == np.inf else (gYD[0], gYD[1])
        cached_bd = [np.sqrt(bsq) for bsq in cached_bd_sq]

        print(f"  [Norm] BD:[{gBD[0]:.3f},{gBD[1]:.3f}] Yaw:[{np.degrees(gYD[0]):.1f},{np.degrees(gYD[1]):.1f}] "
              f"JD:[{gJD[0]:.3f},{gJD[1]:.3f}] S:[{gS[0]:.4f},{gS[1]:.4f}] "
              f"L:[{gL[0]:.2f},{gL[1]:.2f}] O:[{gO[0]:.4f},{gO[1]:.4f}]")

        w = self.w
        dp, par = [], []

        nc0 = (-w['beta']*self._nf(step_data[0]['scores'], *gS)
               + w['gamma']*self._nf(step_data[0]['limit_costs'], *gL)
               + w['delta']*self._nf(step_data[0]['obs_costs'], *gO))
        if start_base is not None:
            start_xy = start_base[:2]
            start_yaw = start_base[2] if len(start_base) >= 3 else 0.0
            d2s = np.linalg.norm(step_data[0]['bases'][:, :2] - start_xy, axis=1)
            yds = np.abs(angle_diff(step_data[0]['base_yaws'], start_yaw))
            dp.append(w['alpha'] * self._nf(d2s, *gBD) + self.yaw_weight * self._nf(yds, *gYD) + nc0)
        else:
            dp.append(nc0)
        par.append(np.full(len(nc0), -1, dtype=int))

        for k in range(1, n):
            cb = step_data[k]['bases'][:, :2]
            nc = len(cb)
            best_pi = np.zeros(nc, dtype=int)
            min_acc = np.full(nc, np.inf)

            prev_keys = step_data[k-1].get('cell_keys', [])
            curr_keys = step_data[k].get('cell_keys', [])
            curr_map = {}
            for j, ck in enumerate(curr_keys):
                curr_map.setdefault(ck, []).append(j)

            for j in range(0, nc, self.chunk):
                je = min(j + self.chunk, nc)
                bd = cached_bd[k-1][:, j:je]
                jd = cached_jd[k-1][:, j:je]
                yd = cached_yd[k-1][:, j:je]
                tm = (w['alpha'] * self._nf(bd, *gBD)
                      + w['eta'] * self._nf(jd, *gJD)
                      + self.yaw_weight * self._nf(yd, *gYD))

                if prev_keys and curr_keys and self.stay_bonus > 0:
                    for i, pk in enumerate(prev_keys):
                        if pk in curr_map:
                            for cj in curr_map[pk]:
                                if j <= cj < je:
                                    tm[i, cj - j] -= self.stay_bonus

                acc = tm + dp[k-1][:, None]
                best_pi[j:je] = np.argmin(acc, axis=0)
                min_acc[j:je] = np.min(acc, axis=0)

            node_cost = (-w['beta']*self._nf(step_data[k]['scores'], *gS)
                         + w['gamma']*self._nf(step_data[k]['limit_costs'], *gL)
                         + w['delta']*self._nf(step_data[k]['obs_costs'], *gO))
            dp.append(min_acc + node_cost)
            par.append(best_pi)

        idx = np.zeros(n, dtype=int)
        idx[-1] = np.argmin(dp[-1])
        for k in range(n-1, 0, -1):
            idx[k-1] = par[k][idx[k]]

        path = np.array([step_data[k]['bases'][idx[k]] for k in range(n)])
        joints = np.array([step_data[k]['joints'][idx[k]] for k in range(n)])
        gnorms = {'bd': gBD, 'jd': gJD, 'yaw': gYD, 'm': gS, 'l': gL, 'o': gO}
        return path, joints, dp[-1][idx[-1]], dp, idx, gnorms


# =====================================================================================
# 3. 路径压缩: 提取合并组
# =====================================================================================
def _mean_quat_from_yaw(yaws):
    yaw = np.arctan2(np.mean(np.sin(yaws)), np.mean(np.cos(yaws)))
    return Rotation.from_euler('z', yaw).as_quat(), yaw


def extract_merge_groups(grid_step_data, best_indices):
    """
    Extract consecutive shared mobile-base pose groups. A group is shared only
    when the selected candidates fall in the same (x, y, yaw) cell.
    """
    n = len(best_indices)
    cells = [grid_step_data[k]['cell_keys'][best_indices[k]] for k in range(n)]

    groups = []
    cur_cell, cur_steps = cells[0], [0]
    for k in range(1, n):
        if cells[k] == cur_cell:
            cur_steps.append(k)
        else:
            groups.append({'steps': cur_steps, 'cell_key': cur_cell})
            cur_cell, cur_steps = cells[k], [k]
    groups.append({'steps': cur_steps, 'cell_key': cur_cell})

    for g in groups:
        bases = np.array([grid_step_data[k]['bases'][best_indices[k]] for k in g['steps']])
        yaws = np.array([grid_step_data[k]['base_yaws'][best_indices[k]] for k in g['steps']])
        g['anchor'] = bases.mean(axis=0)
        g['anchor_quat'], g['anchor_yaw'] = _mean_quat_from_yaw(yaws)

    M = len(groups)
    print(f"\n  Path compression: {n} steps -> {M} mobile-base poses")
    for i, g in enumerate(groups):
        print(f"    Base {i}: steps {g['steps']} -> "
              f"({g['anchor'][0]:.3f}, {g['anchor'][1]:.3f}, yaw={np.degrees(g['anchor_yaw']):.1f} deg)")
    return groups


# =====================================================================================
# 4. FK 优先验证 + 失败时 IK 重试 + 拆分
# =====================================================================================
def verify_shared_positions(groups, grid_step_data, best_indices, tcp_poses, config, obstacles=None):
    """
    对每个组 (包括单 step) 在锚点位置做 FK 验证。

    策略:
    1. FK 验证: 把机器人放到 anchor，设置原始关节角，FK 检查 EE 位置误差
       - 如果误差 < 阈值 → 通过 (绕开 twist 朝向问题)
    2. IK 重试: FK 失败时 (anchor 偏移过大)，尝试在 anchor 处重新 IK
       - 优先尝试：使用原始关节角 orig_q 算出的 FK 姿态 ee_quat 作为目标姿态进行 1 次求解重试。
         由于锚点只是微调，原姿态下有极大概率瞬间收敛并成功。
       - Fallback 遍历: 若优先尝试失败，则 Fallback 遍历 12 个 twist 角度寻找可行解。
    3. 拆分: 仍然失败的 step 独立回退到原始 DP base
    """
    from rm4d.robots.franka import Franka
    from rm4d.robots.simulator import Simulator
    from scipy.spatial.transform import Rotation

    FK_THRESHOLD = 0.03   # 30mm FK 位置误差阈值
    IK_THRESHOLD = 0.03   # 30mm IK 位置误差阈值
    IK_TRIALS = 10        # 每个 twist 的 IK 尝试次数
    TWIST_ANGLES = range(0, 360, 30)  # IK 重试时遍历的 twist 角度

    sim = Simulator(with_gui=False)
    robot = Franka(simulator=sim)
    joint_lower = robot.joint_limits[:, 0]
    joint_upper = robot.joint_limits[:, 1]

    def joints_within_limits(q):
        q = np.asarray(q, dtype=float)
        return (q.shape == joint_lower.shape
                and np.all(np.isfinite(q))
                and np.all(q >= joint_lower - 1e-6)
                and np.all(q <= joint_upper + 1e-6))

    # 动态加载障碍物模型进行物理碰撞检测
    obs_ids = []
    if obstacles is not None:
        for obs in obstacles:
            if obs.get('type') == 'box':
                min_p = np.array(obs['min'])
                max_p = np.array(obs['max'])
                size = max_p - min_p
                center = (min_p + max_p) / 2.0

                col_shape = sim.bullet_client.createCollisionShape(
                    sim.bullet_client.GEOM_BOX, halfExtents=size / 2.0)
                visual_shape = sim.bullet_client.createVisualShape(
                    sim.bullet_client.GEOM_BOX, halfExtents=size / 2.0,
                    rgbaColor=[0.8, 0.2, 0.2, 0.8])

                body_id = sim.bullet_client.createMultiBody(
                    baseMass=0.0,
                    baseCollisionShapeIndex=col_shape,
                    baseVisualShapeIndex=visual_shape,
                    basePosition=center.tolist())
                obs_ids.append(body_id)

    def check_robot_obstacle_collisions():
        for obs_id in obs_ids:
            if sim.bodies_in_collision(robot.robot_id, obs_id):
                return True
        return False

    print(f"\n  [Verify] FK 优先验证 (位置阈值={FK_THRESHOLD*1000:.0f}mm, 姿态阈值=5.0°)")
    final_groups = []

    for gi, g in enumerate(groups):
        anchor = g['anchor']
        anchor_quat = g.get('anchor_quat')
        if anchor_quat is None:
            anchor_quat = Rotation.from_euler('z', g.get('anchor_yaw', 0.0)).as_quat()
        arm_anchor, arm_anchor_quat = mobile_pose_to_arm_pose(anchor, anchor_quat, config)

        ok_steps = []
        fail_steps = []
        new_joints = {}

        for k in g['steps']:
            tgt_pos = np.array(tcp_poses[k][:3])
            orig_q = grid_step_data[k]['joints'][best_indices[k]]
            # 每个 step 使用自己的底座朝向 (关键修复: 不再共用组内第一步的朝向)
            step_quat = grid_step_data[k]['base_quats'][best_indices[k]]

            sim.bullet_client.resetBasePositionAndOrientation(
                robot.robot_id, arm_anchor, arm_anchor_quat)
            sim.bullet_client.stepSimulation()

            # ---- Step A: FK 验证 (用原始关节角) ----
            robot.reset_joint_pos(orig_q)
            ee_pos, ee_quat = robot.forward_kinematics(orig_q)
            fk_err = np.linalg.norm(np.array(ee_pos) - tgt_pos)

            # 计算姿态误差
            ee_z = Rotation.from_quat(ee_quat).apply([0,0,1])
            tgt_z = Rotation.from_euler('xyz', tcp_poses[k][3:], degrees=True).apply([0,0,1])
            z_err = np.degrees(np.arccos(np.clip(np.dot(ee_z, tgt_z), -1, 1)))

            # 距离和姿态双重检验
            fk_passed = False
            if fk_err < FK_THRESHOLD and z_err < 5.0:
                # FK 通过距离和姿态检验，再检查自碰撞与障碍物碰撞
                sim.bullet_client.performCollisionDetection()
                if not robot.in_self_collision() and not check_robot_obstacle_collisions():
                    ok_steps.append(k)
                    new_joints[k] = orig_q
                    print(f"      Step {k}: FK ok → pos_err={fk_err*1000:.1f}mm z_err={z_err:.1f}° ✅")
                    fk_passed = True
                else:
                    coll_type = "self-collision" if robot.in_self_collision() else "obstacle-collision"
                    print(f"      Step {k}: FK fail ({coll_type}) → pos_err={fk_err*1000:.1f}mm z_err={z_err:.1f}° → 转IK")
            else:
                reason = []
                if fk_err >= FK_THRESHOLD:
                    reason.append(f"pos={fk_err*1000:.1f}mm>={FK_THRESHOLD*1000:.0f}mm")
                if z_err >= 5.0:
                    reason.append(f"z={z_err:.1f}°>=5.0°")
                print(f"      Step {k}: FK fail ({', '.join(reason)}) → 转IK")

            if fk_passed:
                continue

            # ---- Step B: IK 重试 ----
            q_sol = None

            # B1. 优先尝试：使用原始 FK 获得的末端执行器姿态 ee_quat 进行校验，初始值为 orig_q
            for trial in range(IK_TRIALS):
                if trial == 0:
                    start_q = orig_q
                elif trial == 1:
                    start_q = np.array(robot.home_conf)
                else:
                    start_q = robot.get_random_joint_config(prevent_collisions=False)

                temp_q = robot._do_inverse_kinematics(
                    tgt_pos, ee_quat, start_q, np.array(robot.home_conf), 150, 1e-4)
                if not joints_within_limits(temp_q):
                    continue
                act_pos, act_quat = robot.forward_kinematics(temp_q)

                pos_diff = np.linalg.norm(np.array(act_pos) - tgt_pos)
                ee_z_ik = Rotation.from_quat(act_quat).apply([0,0,1])
                z_err_ik = np.degrees(np.arccos(np.clip(np.dot(ee_z_ik, tgt_z), -1, 1)))

                if pos_diff < IK_THRESHOLD and z_err_ik < 5.0:
                    robot.reset_joint_pos(temp_q)
                    sim.bullet_client.performCollisionDetection()
                    if not robot.in_self_collision() and not check_robot_obstacle_collisions():
                        q_sol = temp_q
                        print(f"      Step {k}: IK 优先种子成功 (尝试 {trial+1} 次)!")
                        break

            # B2. Fallback: 如果优先尝试失败，再穷举遍历 12 个 twist 角度
            if q_sol is None:
                base_rot = Rotation.from_euler('xyz', tcp_poses[k][3:], degrees=True)
                for twist in TWIST_ANGLES:
                    twist_rot = Rotation.from_euler('z', twist, degrees=True)
                    tgt_quat = (base_rot * twist_rot).as_quat()

                    for trial in range(IK_TRIALS):
                        if trial == 0:
                            start_q = orig_q
                        elif trial == 1:
                            start_q = np.array(robot.home_conf)
                        else:
                            start_q = robot.get_random_joint_config(prevent_collisions=False)

                        temp_q = robot._do_inverse_kinematics(
                            tgt_pos, tgt_quat, start_q, np.array(robot.home_conf), 150, 1e-4)
                        if not joints_within_limits(temp_q):
                            continue
                        act_pos, act_quat = robot.forward_kinematics(temp_q)

                        pos_diff = np.linalg.norm(np.array(act_pos) - tgt_pos)
                        ee_z_ik = Rotation.from_quat(act_quat).apply([0,0,1])
                        z_err_ik = np.degrees(np.arccos(np.clip(np.dot(ee_z_ik, tgt_z), -1, 1)))

                        # 距离 + 姿态 + 碰撞 三重检验
                        if pos_diff < IK_THRESHOLD and z_err_ik < 5.0:
                            robot.reset_joint_pos(temp_q)
                            sim.bullet_client.performCollisionDetection()
                            if not robot.in_self_collision() and not check_robot_obstacle_collisions():
                                q_sol = temp_q
                                break
                    if q_sol is not None:
                        break

            if q_sol is not None:
                ok_steps.append(k)
                new_joints[k] = q_sol

                # 计算并打印 IK 成功信息
                robot.reset_joint_pos(q_sol)
                act_pos, act_quat = robot.forward_kinematics(q_sol)
                err_mm = np.linalg.norm(np.array(act_pos) - tgt_pos) * 1000
                ee_z = Rotation.from_quat(act_quat).apply([0,0,1])
                z_err = np.degrees(np.arccos(np.clip(np.dot(ee_z, tgt_z), -1, 1)))
                print(f"      Step {k}: IK ok → pos_err={err_mm:.1f}mm z_err={z_err:.1f}° ✅")
            else:
                fail_steps.append(k)
                new_joints[k] = orig_q

                # 计算并打印 失败 信息
                robot.reset_joint_pos(orig_q)
                act_pos, act_quat = robot.forward_kinematics(orig_q)
                err_mm = np.linalg.norm(np.array(act_pos) - tgt_pos) * 1000
                ee_z = Rotation.from_quat(act_quat).apply([0,0,1])
                z_err = np.degrees(np.arccos(np.clip(np.dot(ee_z, tgt_z), -1, 1)))
                print(f"      Step {k}: Failed → pos_err={err_mm:.1f}mm z_err={z_err:.1f}° ⚠️")

        # 结果输出 + 拆分
        n_total = len(g['steps'])
        if not fail_steps:
            tag = "FK" if n_total == len(ok_steps) else "IK"
            print(f"    Base {gi}: steps {g['steps']} → ✅ 全部通过 ({tag})")
            final_groups.append({
                **g, 'verified': True,
                'anchor_quat': anchor_quat, 'anchor_yaw': yaw_from_quat(anchor_quat),
                'new_joints': [new_joints[k] for k in g['steps']]
            })
        else:
            print(f"    Base {gi}: steps {g['steps']} → ⚠️ 失败: {fail_steps}")
            if ok_steps:
                ok_bases = np.array([grid_step_data[k]['bases'][best_indices[k]] for k in ok_steps])
                ok_yaws = np.array([grid_step_data[k]['base_yaws'][best_indices[k]] for k in ok_steps])
                ok_quat, ok_yaw = _mean_quat_from_yaw(ok_yaws)
                final_groups.append({
                    'steps': ok_steps, 'cell_key': g['cell_key'],
                    'anchor': ok_bases.mean(axis=0), 'anchor_quat': ok_quat, 'anchor_yaw': ok_yaw,
                    'verified': True,
                    'new_joints': [new_joints[k] for k in ok_steps],
                })
                print(f"      → 保留共享: steps {ok_steps}")

            for fk in fail_steps:
                orig_base = grid_step_data[fk]['bases'][best_indices[fk]]
                orig_quat = grid_step_data[fk]['base_quats'][best_indices[fk]]
                final_groups.append({
                    'steps': [fk], 'cell_key': grid_step_data[fk]['cell_keys'][best_indices[fk]],
                    'anchor': orig_base, 'anchor_quat': orig_quat, 'anchor_yaw': yaw_from_quat(orig_quat),
                    'verified': False,
                    'new_joints': [new_joints[fk]],
                })
                print(f"      → 独立回退: step {fk} → ({orig_base[0]:.3f}, {orig_base[1]:.3f})")

    final_groups.sort(key=lambda g: g['steps'][0])

    M_before, M_after = len(groups), len(final_groups)
    if M_after != M_before:
        print(f"\n  [Verify] 拆分后: {M_before} → {M_after} 个 base 位置")

    sim.disconnect()
    return final_groups


# =====================================================================================
# 路径信息打印
# =====================================================================================
def print_path_details(best_path, best_joints, step_data, best_indices,
                        dp_table, global_norms, start_base, weights):
    def nf(arr, lo, hi):
        return (arr - lo) / (hi - lo) if hi > lo else np.zeros_like(arr)

    SEP, DIV = "=" * 120, "-" * 120
    print("\n" + SEP)
    print(f"{'Step':<5} {'Base(X,Y)':<14} {'BD':>8} {'JD':>8} {'M':>9} "
          f"{'Lim':>7} {'Obs':>7} {'Acc':>8}")
    print(DIV)

    for k in range(len(best_path)):
        idx = best_indices[k]
        cb = best_path[k][:2]
        if k > 0:
            pi = best_indices[k-1]
            rbd = np.linalg.norm(step_data[k-1]['bases'][pi,:2] - step_data[k]['bases'][idx,:2])
            rjd = np.sum(np.abs(step_data[k-1]['joints'][pi] - step_data[k]['joints'][idx]))
        elif start_base is not None:
            rbd = np.linalg.norm(step_data[0]['bases'][idx,:2] - start_base[:2])
            rjd = 0.0
        else:
            rbd = rjd = 0.0

        rm = step_data[k]['scores'][idx]
        rl = step_data[k]['limit_costs'][idx]
        ro = step_data[k]['obs_costs'][idx]
        ac = dp_table[k][idx]

        print(f"[{k}] ({cb[0]:>5.2f},{cb[1]:>5.2f})  bd={rbd:>7.3f} jd={rjd:>7.3f} "
              f"m={rm:>8.4f} l={rl:>6.1f} o={ro:>6.3f} acc={ac:>7.3f}")
    print(DIV)
    print(f"Total Cost: {dp_table[-1][best_indices[-1]]:.4f}  |  Weights: {weights}")
    print(SEP)
