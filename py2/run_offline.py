"""
py2/run_offline.py — 离线流水线入口脚本
执行完整的离线数据包生成流程：
    半平面 IK 采样 → 评分归一化 → 直接打包输出 .pkl
同时生成半平面评分热力图 (2×3)。

使用方法：
    conda activate rm4d
    python py2/run_offline.py
"""
import os
import sys
import multiprocessing

# 确保 py2 根目录在 sys.path 中
_py2_dir = os.path.dirname(os.path.abspath(__file__))
if _py2_dir not in sys.path:
    sys.path.insert(0, _py2_dir)

# 确保项目根目录在 sys.path 中
_project_root = os.path.dirname(_py2_dir)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import config
from offline.sampler import run_sampling
from offline.builder import build_data_package
from utils.visualization import plot_half_plane_heatmaps


def main():
    """离线流水线主入口"""
    import time
    t_start = time.perf_counter()

    print("=" * 70)
    print("  离线数据包生成流水线")
    print("=" * 70)

    # 创建输出目录
    os.makedirs(config.PKL_DIR, exist_ok=True)
    os.makedirs(config.PIC_DIR, exist_ok=True)

    # ============================================
    # 阶段 1: 半平面 IK 采样
    # ============================================
    print("\n--- 阶段 1: 半平面 IK 采样 ---")
    print(f"  分辨率: {config.RESOLUTION}m")
    print(f"  X 范围: {config.X_RANGE}")
    print(f"  Z 范围: {config.Z_RANGE}")
    print(f"  方向数: {config.NUM_DIRECTIONS}")
    print(f"  IK 尝试: {config.IK_TRIALS}")

    t1_0 = time.perf_counter()
    all_results = run_sampling(config)
    t1_1 = time.perf_counter()

    # ============================================
    # 阶段 2: 构建离线数据包
    # ============================================
    print("\n--- 阶段 2: 构建离线数据包 (直接打包，无旋转扩展) ---")
    print(f"  输出路径: {config.EXPORT_PKL_PATH}")

    t2_0 = time.perf_counter()
    export_data, grids, x_coords, z_coords = build_data_package(all_results, config)
    t2_1 = time.perf_counter()

    # ============================================
    # 阶段 3: 可视化
    # ============================================
    print("\n--- 阶段 3: 生成半平面评分热力图 ---")
    heatmap_path = os.path.join(config.PIC_DIR, "0_half_plane_heatmaps.png")
    t3_0 = time.perf_counter()
    plot_half_plane_heatmaps(grids, x_coords, z_coords, config, save_path=heatmap_path)
    t3_1 = time.perf_counter()

    t_calc_total = (t1_1 - t1_0) + (t2_1 - t2_0)

    # ============================================
    # 汇总
    # ============================================
    print("\n" + "=" * 70)
    print("  离线流水线完成!")
    print(f"  数据包: {config.EXPORT_PKL_PATH}")
    print(f"  候选构型数: {len(export_data['sample_scores'])}")
    print(f"  体素词典: {len(export_data['voxel_to_idx'])} 个体素")
    print(f"  热力图: {heatmap_path}")

    # 打印 Profiling 用时分析
    print("\n  [Offline Profiling] 离线段耗时统计:")
    print(f"    - 阶段 1 (采样/读取缓存) 用时: {t1_1 - t1_0:.3f} s")
    print(f"    - 阶段 2 (直接数据包打包) 用时: {t2_1 - t2_0:.3f} s")
    print(f"    - 离线算法纯计算环节总用时   : {t_calc_total:.3f} s")
    print()

    # 计算并打印有值 (可达空间) 的实际 X 和 Z 边界范围
    valid_pts = [k for k, v in all_results.items() if len(v) > 0]
    if valid_pts:
        valid_x = [pt[0] for pt in valid_pts]
        valid_z = [pt[1] for pt in valid_pts]
        print(f"  实际有值 (有效可达空间) 的边界范围:")
        print(f"    X 实际范围: [{min(valid_x):.3f}, {max(valid_x):.3f}] m  (配置: {config.X_RANGE})")
        print(f"    Z 实际范围: [{min(valid_z):.3f}, {max(valid_z):.3f}] m  (配置: {config.Z_RANGE})")
    else:
        print("  警告: 未检测到任何有值的有效采样区域！")

    print("=" * 70)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
