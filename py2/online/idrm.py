"""
py2/online/idrm.py — 逆向可达性地图 (iDRM) 在线查询模块
加载离线数据包 (.pkl)，根据目标 TCP 位姿和障碍物环境执行高速候选点查询。

查询流程：
1. 坐标变换: 世界系 → TCP 局部系
2. 障碍物体素化 + 稀疏矩阵碰撞检测
3. 底座高度约束 (Z ≈ 0)
4. 底座直立约束 (upright_dot > threshold)
5. 返回通过所有筛选的有效候选点
"""
import os
import sys
import time
import pickle
import json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy import sparse
from utils.math_utils import arm_poses_to_mobile_poses, mobile_platform_collision_mask

# 确保 py2 根目录在 sys.path 中
_py2_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _py2_dir not in sys.path:
    sys.path.insert(0, _py2_dir)


class iDRM:
    """逆向可达性地图查询引擎"""

    def __init__(self, config):
        """
        :param config: 配置模块 (py2.config)
        """
        self.config = config
        self.resolution = config.VOXEL_RES
        self.voxel_to_idx = {}
        self.occupied_matrix = None
        self.sample_scores = None
        self.sample_configs = None
        self.sample_base_pos = None
        self.sample_base_quat = None

        # 障碍物体素点缓存
        self._obs_cache = None
        self._cached_pts_world = np.zeros((0, 3))
        self._cached_near_pts_tcp_offset = np.zeros((0, 3))
        self.sample_base_z_local = None

    def _validate_metadata(self, metadata, source_path):
        expected = {
            "model_id": self.config.OFFLINE_MODEL_ID,
            "grid_schema": "origin-anchored-v1",
            "joint_limits_validated": True,
            "resolution": float(self.config.VOXEL_RES),
            "x_range": [float(v) for v in self.config.X_RANGE],
            "z_range": [float(v) for v in self.config.Z_RANGE],
            "y_plane": float(self.config.Y_PLANE),
            "num_directions": int(self.config.NUM_DIRECTIONS),
            "ik_trials": int(self.config.IK_TRIALS),
        }
        actual = metadata if isinstance(metadata, dict) else {}
        mismatches = {
            key: (actual.get(key), value)
            for key, value in expected.items()
            if actual.get(key) != value
        }
        if mismatches:
            raise RuntimeError(
                f"Offline package metadata mismatch for {source_path}: "
                f"{mismatches}. "
                "Run py2/run_offline.py to rebuild it.")

    def load(self, file_path=None):
        """
        加载离线数据包。优先以内存映射 (mmap) 闪载二进制 .npz 包，若不存在则回退加载 .pkl 包。
        """
        # 自适应读取 NPZ 和 PKL 文件路径
        npz_path = getattr(self.config, "EXPORT_NPZ_PATH", None)
        if npz_path is None:
            npz_path = os.path.join(self.config.PKL_DIR, "idrm_3d.npz")

        pkl_path = file_path if file_path is not None else self.config.EXPORT_PKL_PATH

        # 1. 优先尝试极速 NPZ 内存映射加载 (零数据搬运与零反序列化开销)
        if os.path.exists(npz_path):
            print(f"[iDRM] 载入极速二进制包 (内存映射): {npz_path}...")
            t_npz_0 = time.perf_counter()
            loader = np.load(npz_path, mmap_mode='r')
            metadata = (
                json.loads(str(loader["metadata_json"].item()))
                if "metadata_json" in loader.files else {}
            )
            self._validate_metadata(metadata, npz_path)
            self.sample_base_pos = loader['sample_base_pos']
            self.sample_base_quat = loader['sample_base_quat']
            self.sample_scores = loader['sample_scores']
            self.sample_configs = loader['sample_configs']
            self.voxel_hashes = loader['voxel_hashes']
            self.resolution = float(loader['resolution'])

            # 重构 CSC 稀疏碰撞矩阵 (只传指针，零拷贝开销)
            self.occupied_matrix_csc = sparse.csc_matrix(
                (loader['occupied_matrix_csc_data'],
                 loader['occupied_matrix_csc_indices'],
                 loader['occupied_matrix_csc_indptr']),
                shape=loader['occupied_matrix_csc_shape']
            )
            print(f"  [iDRM] npz 闪电加载完成，耗时: {(time.perf_counter() - t_npz_0)*1000:.3f} ms")
        else:
            # 2. Fallback 回退加载 PKL 数据包
            print(f"[iDRM] 未发现 npz 闪载包，回退加载 .pkl 数据包: {pkl_path}...")
            t_pkl_0 = time.perf_counter()
            with open(pkl_path, 'rb') as f:
                data = pickle.load(f)
            self._validate_metadata(data.get("metadata", {}), pkl_path)

            self.sample_base_pos = data['sample_base_pos']
            self.sample_base_quat = data['sample_base_quat']
            self.sample_scores = data['sample_scores']
            self.sample_configs = data['sample_configs']
            self.resolution = data.get('resolution', self.config.VOXEL_RES)

            # 自适应检查：如果离线已经转为 CSC 格式则直接赋值，否则在线转置
            M = data['occupied_matrix']
            if isinstance(M, sparse.csc_matrix):
                self.occupied_matrix_csc = M
            else:
                print("  [Warning] 离线数据为 CSR 格式，正在执行在线 CSC 转换...")
                self.occupied_matrix_csc = M.tocsc()

            self.voxel_to_idx = data['voxel_to_idx']
            # 将字典键排序转为有序数组，以便在 query 里能够使用向量化二分查找
            self.voxel_hashes = np.array(sorted(self.voxel_to_idx.keys()), dtype=np.int64)
            print(f"  [iDRM] pkl 回退加载完成，耗时: {(time.perf_counter() - t_pkl_0)*1000:.3f} ms")

        # 3. 预分配与初始化运算分量
        # 一次性预计算所有样本的局部 Z 轴方向
        # (由于 np.load 可能是只读映射，需转换成 np.array 以免 scipy 内部转 quaternion 时报错)
        self.sample_base_z_local = Rotation.from_quat(np.array(self.sample_base_quat)).apply([0, 0, 1])

        # 提取一维底盘坐标以实现快速一维向量点积
        self.sample_base_x = self.sample_base_pos[:, 0]
        self.sample_base_y = self.sample_base_pos[:, 1]
        self.sample_base_z = self.sample_base_pos[:, 2]

        # 预计算局部系下每个采样底座的三维模长平方
        self.sample_base_mag_sq = np.sum(self.sample_base_pos ** 2, axis=1)

        # === 构建 Block AABB 划分 (在线高度过滤极限剪枝基础) ===
        nx, ny, nz = 8, 8, 8
        x_edges = np.linspace(-1.3, 1.3, nx + 1)
        y_edges = np.linspace(-1.3, 1.3, ny + 1)
        z_edges = np.linspace(-0.6, 1.4, nz + 1)

        ix = np.clip(np.searchsorted(x_edges, self.sample_base_pos[:, 0]) - 1, 0, nx - 1)
        iy = np.clip(np.searchsorted(y_edges, self.sample_base_pos[:, 1]) - 1, 0, ny - 1)
        iz = np.clip(np.searchsorted(z_edges, self.sample_base_pos[:, 2]) - 1, 0, nz - 1)
        block_ids = ix * (ny * nz) + iy * nz + iz

        self._block_to_idxs = {}
        bounds_list = []
        block_ids_list = []

        for b_id in range(nx * ny * nz):
            idxs = np.where(block_ids == b_id)[0]
            self._block_to_idxs[b_id] = idxs
            if len(idxs) > 0:
                pts = self.sample_base_pos[idxs]
                bounds_list.append([
                    pts[:, 0].min(), pts[:, 0].max(),
                    pts[:, 1].min(), pts[:, 1].max(),
                    pts[:, 2].min(), pts[:, 2].max()
                ])
                block_ids_list.append(b_id)

        self._block_bounds = np.array(bounds_list)
        self._block_ids_list = np.array(block_ids_list)

        # 缓存上一个 step 的平面距离筛选索引，实现 O(1) 复用
        self._prev_target_pos = None
        self._cached_step_valid_mask = None

        print(f"  候选构型数: {len(self.sample_scores)}")
        print(f"  稀疏矩阵形状: {self.occupied_matrix_csc.shape}")
        print(f"  AABB 块数量: {len(self._block_ids_list)}")

    def query(self, target_pose_world, obstacles, debug=False, collect_debug=False,
              filter_platform=True):
        """
        在线查询：给定目标 TCP 位姿和障碍物，返回有效的底座候选点。

        :param target_pose_world: (4, 4) 目标 TCP 位姿矩阵 (世界坐标系)
        :param obstacles: list of dict, 障碍物列表
        :param debug: 是否打印逐层筛选统计
        :param collect_debug: 是否保存各层移动底盘点集到 last_query_debug
        :return: (bases, quats, scores, joints, duration)
            - bases: (K, 3) 有效底座世界坐标
            - quats: (K, 4) 有效底座朝向四元数
            - scores: (K,) 操作度评分
            - joints: (K, 7) 关节角
            - duration: 查询耗时 (秒)
        """
        t0 = time.time()

        target_rot_mat = target_pose_world[:3, :3]
        target_pos_world = target_pose_world[:3, 3]

        # ============================================
        # 1. 坐标准备与 Hoisting 缓存
        # ============================================
        target_rot_obj = Rotation.from_matrix(target_rot_mat)

        debug_data = {
            "counts": {
                "total": len(self.sample_scores),
                "height": 0,
                "upright": 0,
                "arm_clear": 0,
                "platform_clear": 0,
            },
            "height_pass": np.zeros((0, 3)),
            "upright_pass": np.zeros((0, 3)),
            "arm_collision": np.zeros((0, 3)),
            "platform_collision": np.zeros((0, 3)),
            "valid": np.zeros((0, 3)),
        }
        self.last_query_debug = debug_data

        corrected_target_pos = target_pos_world.copy()
        corrected_target_pos[2] += self.config.FRANKA_BASE_Z_OFFSET

        def project_indices(sample_indices):
            if not collect_debug or len(sample_indices) == 0:
                return np.zeros((0, 3))
            arm_pos = (
                target_rot_mat @ self.sample_base_pos[sample_indices].T
            ).T + corrected_target_pos
            arm_quat = (
                target_rot_obj
                * Rotation.from_quat(self.sample_base_quat[sample_indices])
            ).as_quat()
            base_pos, _ = arm_poses_to_mobile_poses(
                arm_pos, arm_quat, self.config, project_to_se2=True)
            return base_pos

        # 检测当前 TCP 位置是否和上一次相同 (判断是否属于同一个 Step)
        in_same_step = (self._prev_target_pos is not None and
                        np.allclose(target_pos_world, self._prev_target_pos, atol=1e-5))

        obs_signature = tuple(
            (obs['type'], tuple(obs['min']), tuple(obs['max']))
            for obs in obstacles if obs['type'] == 'box'
        )
        obstacles_changed = self._obs_cache != obs_signature

        if obstacles_changed:
            self._obs_cache = obs_signature
            pts_list = []
            for obs in obstacles:
                if obs['type'] == 'box':
                    min_p, max_p = np.array(obs['min']), np.array(obs['max'])
                    step = self.resolution * 0.5
                    xs = np.arange(min_p[0], max_p[0] + step, step)
                    ys = np.arange(min_p[1], max_p[1] + step, step)
                    zs = np.arange(min_p[2], max_p[2] + step, step)
                    X, Y, Z = np.meshgrid(xs, ys, zs, indexing='ij')
                    pts_list.append(np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]))
            self._cached_pts_world = (
                np.vstack(pts_list) if pts_list else np.zeros((0, 3)))

        if not in_same_step or obstacles_changed:
            self._prev_target_pos = target_pos_world.copy()

            # 一次性在 step 级别计算并过滤出 near 障碍物的 TCP 偏移量，并做 0.03m 网格体素降采样
            if len(self._cached_pts_world) > 0:
                dists_xy_sq = (self._cached_pts_world[:, 0] - target_pos_world[0]) ** 2 + \
                              (self._cached_pts_world[:, 1] - target_pos_world[1]) ** 2
                near_mask = dists_xy_sq < (1.25 ** 2)
                near_pts = self._cached_pts_world[near_mask]
                if len(near_pts) > 0:
                    # 在 step 级别对障碍物进行 0.03m 分辨率体素降采样，消除 80% 的冗余点
                    near_v = np.floor(near_pts / self.resolution).astype(np.int32)
                    _, uniq_idx = np.unique(near_v, axis=0, return_index=True)
                    near_pts_uniq = near_pts[uniq_idx]
                    self._cached_near_pts_tcp_offset = near_pts_uniq - target_pos_world
                else:
                    self._cached_near_pts_tcp_offset = np.zeros((0, 3))
            else:
                self._cached_near_pts_tcp_offset = np.zeros((0, 3))

        # This crop depends on TCP orientation, so recompute it for every twist.
        # Only the world-space obstacle offsets are cached at the step level.
        near_pts_tcp_offset_filtered = np.zeros((0, 3))
        if len(self._cached_near_pts_tcp_offset) > 0:
            pts_tcp = self._cached_near_pts_tcp_offset @ target_rot_mat
            valid_z_mask = (pts_tcp[:, 2] >= -0.55) & (pts_tcp[:, 2] <= 1.35)
            near_pts_tcp_offset_filtered = self._cached_near_pts_tcp_offset[valid_z_mask]

        # ============================================
        # 2. 漏斗第一层：高度筛选 (AABB 块粗过滤 + 精细子集精确筛选)
        # ============================================
        r20, r21, r22 = target_rot_mat[2, 0], target_rot_mat[2, 1], target_rot_mat[2, 2]
        corrected_target_pos_z = target_pos_world[2] + self.config.FRANKA_BASE_Z_OFFSET
        desired_arm_base_z = float(self.config.BASE_TO_ARM_TRANSLATION[2])
        tol = self.config.BASE_Z_TOLERANCE

        # 2.1 极速向量化计算所有 Block 在当前旋转朝向下的 Z 轴上下界范围
        x_proj_0 = self._block_bounds[:, 0] * r20
        x_proj_1 = self._block_bounds[:, 1] * r20
        x_min_proj = np.minimum(x_proj_0, x_proj_1)
        x_max_proj = np.maximum(x_proj_0, x_proj_1)

        y_proj_0 = self._block_bounds[:, 2] * r21
        y_proj_1 = self._block_bounds[:, 3] * r21
        y_min_proj = np.minimum(y_proj_0, y_proj_1)
        y_max_proj = np.maximum(y_proj_0, y_proj_1)

        z_proj_0 = self._block_bounds[:, 4] * r22
        z_proj_1 = self._block_bounds[:, 5] * r22
        z_min_proj = np.minimum(z_proj_0, z_proj_1)
        z_max_proj = np.maximum(z_proj_0, z_proj_1)

        block_z_min = x_min_proj + y_min_proj + z_min_proj + corrected_target_pos_z
        block_z_max = x_max_proj + y_max_proj + z_max_proj + corrected_target_pos_z

        # 2.2 The offline samples describe frame A. With a ground-level B frame,
        # frame A must lie at the fixed mounting height T_BA.z, not at Z=0.
        intersect_mask = ((block_z_min <= desired_arm_base_z + tol)
                          & (block_z_max >= desired_arm_base_z - tol))
        active_block_ids = self._block_ids_list[intersect_mask]

        if len(active_block_ids) == 0:
            duration = time.time() - t0
            return (np.array([]), np.array([]), np.array([]), np.array([]), duration)

        candidate_idxs = np.concatenate([self._block_to_idxs[b_id] for b_id in active_block_ids])

        # 2.3 精确高度过滤
        world_base_z = (self.sample_base_x[candidate_idxs] * r20) + \
                       (self.sample_base_y[candidate_idxs] * r21) + \
                       (self.sample_base_z[candidate_idxs] * r22) + corrected_target_pos_z

        sub_mask = np.abs(world_base_z - desired_arm_base_z) < tol
        valid_idx = candidate_idxs[sub_mask]
        debug_data["counts"]["height"] = len(valid_idx)
        debug_data["height_pass"] = project_indices(valid_idx)

        if len(valid_idx) == 0:
            duration = time.time() - t0
            return (np.array([]), np.array([]), np.array([]), np.array([]), duration)

        # ============================================
        # 3. 漏斗第二层：直立性对齐检测 (由于点积计算极其廉价且筛选效率高达99%，我们将其前置)
        # ============================================
        sub_z_local = self.sample_base_z_local[valid_idx]
        upright_dots = (sub_z_local[:, 0] * r20) + (sub_z_local[:, 1] * r21) + (sub_z_local[:, 2] * r22)

        mask_upright = upright_dots > self.config.UPRIGHT_THRESHOLD
        valid_idx = valid_idx[mask_upright]
        debug_data["counts"]["upright"] = len(valid_idx)
        debug_data["upright_pass"] = project_indices(valid_idx)

        if len(valid_idx) == 0:
            duration = time.time() - t0
            return (np.array([]), np.array([]), np.array([]), np.array([]), duration)

        # ============================================
        # 4. 漏斗第三层：避障碰撞检测 (Lazy 碰撞检测：使用循环外过滤后的体素子集 - 优化 3)
        # ============================================
        obs_v_indices = []
        if len(near_pts_tcp_offset_filtered) > 0:
            pts_tcp = near_pts_tcp_offset_filtered @ target_rot_mat

            v_indices = np.floor(pts_tcp / self.resolution).astype(np.int32)

            OFFSET_COORD = 400
            H = ((v_indices[:, 0] + OFFSET_COORD) +
                 (v_indices[:, 1] + OFFSET_COORD) * 1000 +
                 (v_indices[:, 2] + OFFSET_COORD) * 1000000)

            unique_H = np.unique(H)

            # 采用 C 级别向量化二分查找，完全免除庞大 Python 字典反序列化和遍历耗时
            idx = np.searchsorted(self.voxel_hashes, unique_H)
            idx_safe = np.minimum(idx, len(self.voxel_hashes) - 1)
            valid = (idx < len(self.voxel_hashes)) & (self.voxel_hashes[idx_safe] == unique_H)
            obs_v_indices = idx[valid]

        is_invalid_sub = np.zeros(len(valid_idx), dtype=bool)
        if len(obs_v_indices) > 0:
            # 采用极速 CSC 稀疏列检索，规避 1200+ 行拼接和大表 fancy indexing
            csc_indptr = self.occupied_matrix_csc.indptr
            csc_indices = self.occupied_matrix_csc.indices

            obs_mask = np.zeros(self.occupied_matrix_csc.shape[0], dtype=bool)
            obs_mask[obs_v_indices] = True

            for idx_in_sub, c in enumerate(valid_idx):
                row_idxs = csc_indices[csc_indptr[c] : csc_indptr[c+1]]
                if np.any(obs_mask[row_idxs]):
                    is_invalid_sub[idx_in_sub] = True

        arm_collision_idx = valid_idx[is_invalid_sub]
        valid_idx = valid_idx[~is_invalid_sub]
        debug_data["counts"]["arm_clear"] = len(valid_idx)
        debug_data["arm_collision"] = project_indices(arm_collision_idx)
        if len(valid_idx) == 0:
            duration = time.time() - t0
            return (np.array([]), np.array([]), np.array([]), np.array([]), duration)

        # ============================================
        # 5. 漏斗第四层：收尾
        # ============================================
        sub_base_pos = self.sample_base_pos[valid_idx]

        # First recover the arm-base world pose T_WA from the RM4D-style sample.
        world_arm_pos = (target_rot_mat @ sub_base_pos.T).T + corrected_target_pos
        world_arm_rots_obj = target_rot_obj * Rotation.from_quat(self.sample_base_quat[valid_idx])
        world_arm_quat = world_arm_rots_obj.as_quat()

        # Scheme B: convert arm-base candidates to true mobile-base poses T_WB
        # using the fixed mount transform T_BA, then filter the yawed platform.
        world_base_pos, world_base_quat = arm_poses_to_mobile_poses(
            world_arm_pos, world_arm_quat, self.config, project_to_se2=True)

        platform_invalid = (mobile_platform_collision_mask(
            world_base_pos, world_base_quat, obstacles, self.config)
            if filter_platform else np.zeros(len(world_base_pos), dtype=bool))
        if collect_debug:
            debug_data["platform_collision"] = world_base_pos[platform_invalid].copy()
        if np.any(platform_invalid):
            valid_idx = valid_idx[~platform_invalid]
            world_base_pos = world_base_pos[~platform_invalid]
            world_base_quat = world_base_quat[~platform_invalid]

        debug_data["counts"]["platform_clear"] = len(valid_idx)
        if collect_debug:
            debug_data["valid"] = world_base_pos.copy()

        if len(valid_idx) == 0:
            duration = time.time() - t0
            return (np.array([]), np.array([]), np.array([]), np.array([]), duration)

        if debug:
            n_total = len(self.sample_scores)
            n_valid = len(valid_idx)
            print(f"  [Debug Query] Total samples    : {n_total}")
            print(f"    Pass ALL (valid mobile-base poses) : {n_valid} ({100*n_valid/n_total:.4f}%)")

        duration = time.time() - t0

        return (world_base_pos,
                world_base_quat,
                self.sample_scores[valid_idx],
                self.sample_configs[valid_idx],
                duration)
