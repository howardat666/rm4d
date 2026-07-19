"""
py2/offline/builder.py — 离线数据包构建模块
从半平面采样缓存出发，执行：
1. 动态归一化与 Composite Score 计算
2. 直接打包 (不做旋转扩展，旋转由在线阶段 twist 完成)
3. 构建 CSR 稀疏碰撞矩阵
4. 输出 .pkl 数据包 (供在线 iDRM 查询使用)

设计决策:
- 取消了无意义的绕 Z 轴旋转扩展 (仅改变 q[0]，不改变候选点 XY 位置)
- 真正的空间多样性由在线阶段的 twist 旋转提供
- 体素在 TCP 局部坐标系下是绝对不变量
"""
import os
import sys
import gc
import json
import numpy as np
import pickle
from scipy.sparse import csr_matrix
from tqdm import tqdm

# 确保 py2 根目录在 sys.path 中
_py2_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _py2_dir not in sys.path:
    sys.path.insert(0, _py2_dir)


def _filter_joint_limit_hits(all_results, config):
    """Remove invalid cached IK results before scoring and packaging."""
    lower = np.asarray(config.FRANKA_Q_MIN, dtype=float)
    upper = np.asarray(config.FRANKA_Q_MAX, dtype=float)
    filtered = {}
    invalid_count = 0

    for key, hits in all_results.items():
        valid_hits = []
        for hit in hits:
            q = np.asarray(hit.get("q", []), dtype=float)
            valid = (
                q.shape == lower.shape
                and np.all(np.isfinite(q))
                and np.all(q >= lower - 1e-6)
                and np.all(q <= upper + 1e-6)
            )
            if valid:
                valid_hits.append(hit)
            else:
                invalid_count += 1
        filtered[key] = valid_hits

    if invalid_count:
        print(
            f"[Builder] 关节限位过滤: 移除 {invalid_count} 个越界/无效 IK 构型；"
            "原始增量缓存保留不变")
    return filtered


def _compute_scores_and_normalize(all_results, config):
    """
    对采样结果进行动态归一化并计算 Composite Score。

    :param all_results: {(x, z): [hit_data, ...]} 采样结果
    :param config: 配置模块
    :return: (valid_2d, grids, x_coords, z_coords)
    """
    print("[Builder] 计算动态归一化...")

    # 延迟导入 pybullet — 只在需要时加载
    import pybullet as _p

    WEIGHTS = config.SAMPLING_WEIGHTS
    NUM_DIRECTIONS = config.NUM_DIRECTIONS

    # 收集所有有效网格点的统计数据
    results_list = [hs for hs in all_results.values() if hs]
    if not results_list:
        raise ValueError("没有找到任何有效的采样结果！")

    avg_m_list = [np.mean([h["metrics"]["manip"] for h in hs]) for hs in results_list]
    avg_l_list = [np.mean([h["metrics"]["margin"] for h in hs]) for hs in results_list]
    avg_c_list = [np.mean([h["metrics"]["cond"] for h in hs]) for hs in results_list]
    avg_d_list = [len(hs) / NUM_DIRECTIONS for hs in results_list]

    # 动态归一化因子
    norm_factors = {
        "avg_m": max(np.max(avg_m_list), 1e-8),
        "margin": max(np.max(avg_l_list), 1e-8),
        "cond": max(np.max(avg_c_list), 1e-8),
        "density": max(np.max(avg_d_list), 1e-8),
    }
    print(f"  归一化基准 (Max of Averages): {norm_factors}")

    # 构建网格坐标
    x_coords = sorted(set(k[0] for k in all_results.keys()))
    z_coords = sorted(set(k[1] for k in all_results.keys()))
    nx, nz = len(x_coords), len(z_coords)

    # 填充可视化网格
    grids = {k: np.zeros((nz, nx)) for k in ["score", "density", "avg_m", "max_m", "margin", "cond"]}

    for i, z in enumerate(z_coords):
        for j, x in enumerate(x_coords):
            hits = all_results.get((round(x, 4), round(z, 4)), [])
            if not hits:
                continue
            dens = len(hits) / NUM_DIRECTIONS
            m_list = [h["metrics"]["manip"] for h in hits]
            l_list = [h["metrics"]["margin"] for h in hits]
            c_list = [h["metrics"]["cond"] for h in hits]
            grids["density"][i, j] = dens
            grids["avg_m"][i, j] = np.mean(m_list)
            grids["max_m"][i, j] = np.max(m_list)
            grids["margin"][i, j] = np.mean(l_list)
            grids["cond"][i, j] = np.mean(c_list)

    # 计算 Composite Score 网格
    for i in range(nz):
        for j in range(nx):
            if grids["density"][i, j] == 0:
                continue
            grids["score"][i, j] = (
                WEIGHTS["manipulability"] * (grids["avg_m"][i, j] / norm_factors["avg_m"]) +
                WEIGHTS["limit_margin"] * (grids["margin"][i, j] / norm_factors["margin"]) +
                WEIGHTS["inv_condition"] * (grids["cond"][i, j] / norm_factors["cond"]) +
                WEIGHTS["reach_density"] * (grids["density"][i, j] / norm_factors["density"])
            )

    # 构建 valid_2d 列表 — 每个有效构型直接打包 (不做旋转复印)
    valid_2d = []
    for (px, pz), hits in all_results.items():
        if not hits:
            continue

        dens = len(hits) / NUM_DIRECTIONS
        avg_score = (
            WEIGHTS["manipulability"] * (np.mean([h["metrics"]["manip"] for h in hits]) / norm_factors["avg_m"]) +
            WEIGHTS["limit_margin"] * (np.mean([h["metrics"]["margin"] for h in hits]) / norm_factors["margin"]) +
            WEIGHTS["inv_condition"] * (np.mean([h["metrics"]["cond"] for h in hits]) / norm_factors["cond"]) +
            WEIGHTS["reach_density"] * (dens / norm_factors["density"])
        )

        for hit in hits:
            tp = [float(px), config.Y_PLANE, float(pz)]
            tq = hit["ee_quat"]
            # 计算底座在 TCP 局部坐标系下的相对位置
            inv_p, inv_q = _p.invertTransform(tp, tq)
            b_ee, b_q_ee = _p.multiplyTransforms(inv_p, inv_q, [0, 0, 0.01], [0, 0, 0, 1])

            # voxels 从 sampler 返回的是 list of [int, int, int]，转回 numpy
            voxels_np = np.array(hit["voxels"], dtype=np.int16)

            valid_2d.append({
                "pos": np.array(b_ee),
                "quat": b_q_ee,
                "score": avg_score,
                "q": np.array(hit["q"]),
                "voxels_base": voxels_np,
            })

    print(f"  有效构型数: {len(valid_2d)}")
    return valid_2d, grids, x_coords, z_coords


def _build_package(valid_2d, config):
    """
    直接将 2D 半平面构型打包为 iDRM 数据包 + CSR 碰撞矩阵。
    不做旋转扩展 — 空间多样性由在线 twist 旋转提供。

    :param valid_2d: list of dict, 有效构型列表
    :param config: 配置模块
    :return: dict, 数据包内容
    """
    import time
    t_start = time.perf_counter()

    VOXEL_RES = config.VOXEL_RES
    n = len(valid_2d)
    print(f"[Builder] 直接打包 {n} 个构型 (无旋转扩展)...")

    f_pos = np.array([item["pos"] for item in valid_2d])
    f_quat = np.array([item["quat"] for item in valid_2d])
    f_scores = np.array([item["score"] for item in valid_2d])
    f_configs = np.array([item["q"] for item in valid_2d])
    metadata = {
        "model_id": config.OFFLINE_MODEL_ID,
        "grid_schema": "origin-anchored-v1",
        "robot": "franka_panda166",
        "arm_dof": 7,
        "joint_limits_validated": True,
        "occupancy": "arm_only_skeleton",
        "resolution": float(VOXEL_RES),
        "x_range": [float(v) for v in config.X_RANGE],
        "z_range": [float(v) for v in config.Z_RANGE],
        "y_plane": float(config.Y_PLANE),
        "num_directions": int(config.NUM_DIRECTIONS),
        "ik_trials": int(config.IK_TRIALS),
    }

    # =========================================================
    # 构建 CSR 稀疏碰撞矩阵
    # =========================================================
    print("  构建体素张量...")
    OFFSET_COORD = 400

    t_flat_0 = time.perf_counter()
    V_list, C_list = [], []
    for i, item in enumerate(valid_2d):
        vox = item["voxels_base"]
        V_list.append(vox)
        C_list.append(np.full(len(vox), i, dtype=np.int32))

    V_all = np.vstack(V_list)
    C_all = np.concatenate(C_list)
    del V_list, C_list
    gc.collect()
    t_flat_1 = time.perf_counter()

    print(f"  体素总量: {len(V_all)}")

    # 3D 坐标 Hash
    t_hash_0 = time.perf_counter()
    H_1d = ((V_all[:, 0].astype(np.int32) + OFFSET_COORD) +
            (V_all[:, 1].astype(np.int32) + OFFSET_COORD) * 1000 +
            (V_all[:, 2].astype(np.int32) + OFFSET_COORD) * 1000000)

    # 位运算缝合去重
    packed = H_1d.astype(np.int64) | (C_all.astype(np.int64) << 32)
    unique_packed = np.unique(packed)
    unique_H = (unique_packed & 0xFFFFFFFF).astype(np.int32)
    unique_C = (unique_packed >> 32).astype(np.int32)
    del packed, unique_packed, H_1d, V_all, C_all
    gc.collect()
    t_hash_1 = time.perf_counter()

    # 构建体素词典
    t_dict_0 = time.perf_counter()
    unique_hashes = np.unique(unique_H)
    print(f"  构建体素词典: {len(unique_hashes)} 个唯一体素...")

    # 直接使用 64位整数哈希作为键，免去元组生成
    voxel_to_idx = {int(h): row for row, h in enumerate(unique_hashes)}
    t_dict_1 = time.perf_counter()

    # searchsorted 映射 (内存安全)
    t_csr_0 = time.perf_counter()
    sorted_hashes = unique_hashes
    final_rows = np.searchsorted(sorted_hashes, unique_H).astype(np.int32)

    # CSR 稀疏矩阵
    print(f"  压缩 CSR 稀疏矩阵: {len(unique_hashes)} Rows x {n} Cols...")
    M = csr_matrix(
        (np.ones(len(final_rows), dtype=bool), (final_rows, unique_C)),
        shape=(len(unique_hashes), n)
    )

    del final_rows, unique_H, unique_C
    gc.collect()
    t_csr_1 = time.perf_counter()

    # 离线时预先将矩阵转为 CSC 列压缩格式，在线无需任何额外开销
    print("  将稀疏矩阵转为 CSC 格式...")
    M_csc = M.tocsc()

    # 导出为原生 npz 文件，支持闪电加载与内存映射
    npz_path = config.EXPORT_NPZ_PATH
    os.makedirs(os.path.dirname(npz_path), exist_ok=True)
    np.savez(npz_path,
             metadata_json=np.array(json.dumps(metadata, sort_keys=True)),
             sample_base_pos=f_pos,
             sample_base_quat=f_quat,
             sample_scores=f_scores,
             sample_configs=f_configs,
             voxel_hashes=unique_hashes,
             resolution=np.array(VOXEL_RES),
             occupied_matrix_csc_data=M_csc.data,
             occupied_matrix_csc_indices=M_csc.indices,
             occupied_matrix_csc_indptr=M_csc.indptr,
             occupied_matrix_csc_shape=M_csc.shape)
    print(f"  [Builder] npz 数据包已导出: {npz_path}")

    export_data = {
        "metadata": metadata,
        "sample_base_pos": f_pos,
        "sample_base_quat": f_quat,
        "sample_scores": f_scores,
        "sample_configs": f_configs,
        "voxel_to_idx": voxel_to_idx,
        "occupied_matrix": M_csc,  # 直接存入 CSC 格式，向后兼容 PKL 加载时省去转置
        "resolution": VOXEL_RES,
    }

    t_total = time.perf_counter() - t_start
    print(f"  [Builder Profiling] 耗时细分:")
    print(f"    - 体素展开与内存整理: {(t_flat_1 - t_flat_0)*1000:.1f} ms")
    print(f"    - 3D哈希计算与位拼接去重: {(t_hash_1 - t_hash_0)*1000:.1f} ms")
    print(f"    - 整数键哈希词典构建: {(t_dict_1 - t_dict_0)*1000:.1f} ms")
    print(f"    - Searchsorted映射与CSC矩阵构造: {(t_csr_1 - t_csr_0)*1000:.1f} ms")
    print(f"    - 打包总耗时: {t_total:.3f} s")
    print(f"  数据包: {n} 个候选构型, {len(unique_hashes)} 个体素")
    return export_data


def build_data_package(all_results, config):
    """
    从采样结果构建完整的离线数据包。

    :param all_results: 采样结果 dict
    :param config: 配置模块
    :return: (export_data, grids, x_coords, z_coords)
    """
    # 1. 先清理 PyBullet 可能返回的越界 IK，再评分与归一化。该过滤也
    #    适用于旧的增量缓存，因此无需为了限位修正重算全部网格点。
    filtered_results = _filter_joint_limit_hits(all_results, config)
    valid_2d, grids, x_coords, z_coords = _compute_scores_and_normalize(
        filtered_results, config)

    if not valid_2d:
        raise ValueError("没有找到任何有效的 2D 构型！")

    # 2. 直接打包 (不做旋转)
    export_data = _build_package(valid_2d, config)

    # 3. 保存数据包
    export_path = config.EXPORT_PKL_PATH
    os.makedirs(os.path.dirname(export_path), exist_ok=True)
    with open(export_path, 'wb') as f:
        pickle.dump(export_data, f)
    print(f"[Builder] 数据包已导出: {export_path}")

    return export_data, grids, x_coords, z_coords
