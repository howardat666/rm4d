"""
py2/utils/visualization.py — 统一可视化模块
提供半平面热力图、Viterbi 路径图、代价地图等标准绘图接口。
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, FancyArrow, Wedge
from scipy.spatial.transform import Rotation


# ==========================================================================
# 全局绘图风格
# ==========================================================================
# 6 步专用配色: 蓝/橙/绿/红/深紫/青 (相邻步颜色差异最大化)
STEP_COLORS = [
    '#1f77b4',  # Step 0: 蓝
    '#ff7f8e',  # Step 1: 粉
    '#2ca02c',  # Step 2: 绿
    '#d62728',  # Step 3: 红
    '#7b2d8e',  # Step 4: 深紫
    '#17becf',  # Step 5: 青
]

STYLE = {
    'figsize': (8, 8),
    'cmap': 'viridis',
    'obstacle': {'edgecolor': 'red', 'facecolor': 'gray', 'alpha': 0.3, 'hatch': '//'},
}


def _draw_obstacles(ax, obstacles, label_first=True):
    """在给定 axes 上绘制所有障碍物矩形。"""
    for i, obs in enumerate(obstacles):
        label = 'Obstacle' if (i == 0 and label_first) else ""
        rect = plt.Rectangle(
            (obs['min'][0], obs['min'][1]),
            obs['max'][0] - obs['min'][0],
            obs['max'][1] - obs['min'][1],
            facecolor=STYLE['obstacle']['facecolor'],
            edgecolor='black',
            linewidth=1.5,
            alpha=STYLE['obstacle']['alpha'],
            hatch=STYLE['obstacle']['hatch'],
            label=label,
            zorder=12,
        )
        ax.add_patch(rect)


# ==========================================================================
# 1. 半平面评分热力图 (2x3 矩阵布局)
# ==========================================================================
def plot_half_plane_heatmaps(grids, x_coords, z_coords, config, save_path=None):
    """
    绘制半平面 IK 采样的 2x3 评分热力图。

    :param grids: dict 包含 score, density, avg_m, max_m, margin, cond 网格
    :param x_coords: X 坐标列表
    :param z_coords: Z 坐标列表
    :param config: 配置对象 (需要 RESOLUTION, NUM_DIRECTIONS)
    :param save_path: 保存路径
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    plt.subplots_adjust(left=0.06, right=0.94, top=0.93, bottom=0.07, wspace=0.25, hspace=0.22)

    X, Z = np.meshgrid(x_coords, z_coords)
    CMAP = 'magma'

    plot_configs = [
        (grids["score"], "Composite Score", axes[0, 0]),
        (grids["density"], "Reachability Density", axes[0, 1]),
        (grids["avg_m"], "Avg Manipulability", axes[0, 2]),
        (grids["max_m"], "Max Manipulability", axes[1, 0]),
        (grids["margin"], "Avg Joint Margin", axes[1, 1]),
        (grids["cond"], "Avg Inv Condition", axes[1, 2]),
    ]

    for data, title, ax in plot_configs:
        im = ax.pcolormesh(X, Z, data, cmap=CMAP, shading='nearest')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title, fontsize=11)
        # 扩展范围以显示完整边缘像素
        ax.set_xlim(config.X_RANGE[0] - config.RESOLUTION / 2,
                     config.X_RANGE[1] + config.RESOLUTION / 2)
        ax.set_ylim(config.Z_RANGE[0] - config.RESOLUTION / 2,
                     config.Z_RANGE[1] + config.RESOLUTION / 2)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel("X (m)", fontsize=9)
        ax.set_ylabel("Z (m)", fontsize=9)
        ax.grid(True, alpha=0.1, linestyle=':')

    plt.suptitle(
        f"Half-Plane Robot Analysis (Res={config.RESOLUTION}m, "
        f"Directions={config.NUM_DIRECTIONS})",
        fontsize=14
    )

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
        print(f"半平面热力图已保存: {save_path}")
    plt.show()


# ==========================================================================
# 2. Viterbi 最优路径结果图 (图1)
# ==========================================================================
def plot_viterbi_result(best_path, step_data, tcp_poses, obstacles,
                         start_base, weights, groups=None, save_path=None):
    """
    绘制 Viterbi 规划最优路径：候选点云 + 最优路径箭头 + TCP 朝向 + 合并组标注。
    """
    n_steps = len(tcp_poses)
    colors = STEP_COLORS[:n_steps]

    fig, ax = plt.subplots(figsize=(8, 8))
    _draw_obstacles(ax, obstacles)

    # 候选点云 + TCP 朝向箭头
    for k in range(n_steps):
        ax.scatter(step_data[k]['bases'][:, 0], step_data[k]['bases'][:, 1],
                   s=5, alpha=0.6, color=colors[k])
        tcp_x, tcp_y = tcp_poses[k][0], tcp_poses[k][1]
        ax.scatter(tcp_x, tcp_y, marker='*', s=200,
                   color=colors[k], edgecolors='black', linewidth=1.0, zorder=15)
        rot = Rotation.from_euler('xyz', tcp_poses[k][3:], degrees=True)
        z_proj = rot.apply([0, 0, 1])
        arrow = FancyArrow(tcp_x, tcp_y, z_proj[0], z_proj[1],
                           width=0.03, head_width=0.10, head_length=0.07,
                           length_includes_head=True,
                           facecolor=colors[k], edgecolor='black',
                           linewidth=1.0, zorder=17)
        ax.add_patch(arrow)

    # 起始点
    ax.scatter(start_base[0], start_base[1], color='black', s=50,
               zorder=30, label='Start Base')

    # 最优路径箭头
    ax.annotate('', xy=(best_path[0, 0], best_path[0, 1]),
                xytext=(start_base[0], start_base[1]),
                arrowprops=dict(arrowstyle='->', color='black', lw=1.5))
    for k in range(n_steps - 1):
        ax.annotate('', xy=(best_path[k + 1, 0], best_path[k + 1, 1]),
                     xytext=(best_path[k, 0], best_path[k, 1]),
                     arrowprops=dict(arrowstyle='->', color='black', lw=1.5,
                                     mutation_scale=20))

    # 路径点 (每步颜色, 统一为s=50，带黑色边框)
    for k in range(n_steps):
        ax.scatter(best_path[k, 0], best_path[k, 1], color=colors[k],
                   s=50, edgecolors='black', linewidth=1.5, zorder=20,
                   label=f'Step {k}')

    # 合并组标注
    if groups:
        merge_cmap = plt.get_cmap('Set1')
        for gi, g in enumerate(groups):
            if len(g['steps']) > 1:
                a = g['anchor']
                circle = plt.Circle((a[0], a[1]), 0.08, fill=False,
                                    edgecolor=merge_cmap(gi % 9), linewidth=2.5,
                                    linestyle='--', zorder=25)
                ax.add_patch(circle)
                ax.text(a[0]+0.09, a[1]+0.05, f"Grp{gi}:{g['steps']}",
                        fontsize=7, color=merge_cmap(gi % 9), fontweight='bold', zorder=26)

    M = len(groups) if groups else '?'
    ax.set_title(f"Viterbi Path ({n_steps} steps → {M} bases)\nWeights: {weights}")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.legend(loc='lower left', fontsize='small')
    ax.grid(True, linestyle=':')
    ax.axis('equal')

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        print(f"路径结果图已保存: {save_path}")
    plt.show()


# ==========================================================================
# 3. 全局合并大表可视化 (图2)
# ==========================================================================
def plot_global_grid_map(grid_step_data, grid_info, tcp_poses, obstacles,
                          best_indices=None, groups=None, save_path=None):
    """
    在一张 XY 大图上显示全局网格合并结果。
    每个格子按被多少个 step 覆盖着色，高亮选中路径和共享区域。
    """
    n_steps = len(tcp_poses)
    grid_res = grid_info.get('grid_res', 0.05)

    # The planner state is (x,y,yaw). First count the steps sharing each full
    # pose cell, then collapse yaw by taking the best same-yaw coverage at XY.
    # This avoids claiming that steps requiring different yaws share one pose.
    pose_steps = {}
    for k in range(n_steps):
        for ck in grid_step_data[k].get('cell_keys', []):
            pose_steps.setdefault(tuple(ck), set()).add(k)

    xy_step_count = {}
    for (ci, cj, _), steps_set in pose_steps.items():
        xy_key = (ci, cj)
        xy_step_count[xy_key] = max(
            xy_step_count.get(xy_key, 0), len(steps_set))

    fig, ax = plt.subplots(figsize=(10, 10))
    _draw_obstacles(ax, obstacles)

    max_count = max(xy_step_count.values()) if xy_step_count else 1
    cmap_grid = plt.get_cmap('YlOrRd')
    count_norm = Normalize(vmin=1, vmax=max_count)

    # 绘制所有格子方块
    for (ci, cj), count in xy_step_count.items():
        x0, y0 = ci * grid_res, cj * grid_res
        color = cmap_grid(count_norm(count))
        rect = plt.Rectangle((x0, y0), grid_res, grid_res,
                              facecolor=color, edgecolor='gray',
                              linewidth=0.2, alpha=1.0)
        ax.add_patch(rect)

    # 颜色条
    sm = plt.cm.ScalarMappable(cmap=cmap_grid, norm=count_norm)
    cbar = plt.colorbar(sm, ax=ax, shrink=0.7)
    cbar.set_label('Steps Covered', fontsize=10)
    cbar.set_ticks(range(1, max_count + 1))

    # 选中路径标注 (统一s=50且加黑色边框)
    if best_indices is not None:
        for k in range(n_steps):
            idx = best_indices[k]
            bx, by = grid_step_data[k]['bases'][idx, 0], grid_step_data[k]['bases'][idx, 1]
            sc = STEP_COLORS[k % len(STEP_COLORS)]
            ax.scatter(bx, by, color=sc, s=50, marker='o', edgecolors='black',
                       linewidth=1.5, zorder=20)
            ax.text(bx + 0.02, by + 0.02, f'S{k}', fontsize=7,
                    color=sc, fontweight='bold', zorder=21)

    # 合并组标注
    if groups:
        merge_cmap = plt.get_cmap('Set1')
        for gi, g in enumerate(groups):
            if len(g['steps']) > 1:
                a = g['anchor']
                gc = merge_cmap(gi % 9)
                circle = plt.Circle((a[0], a[1]), 0.12, fill=False,
                                    edgecolor=gc, linewidth=3, linestyle='--', zorder=25)
                ax.add_patch(circle)
                step_str = ','.join(str(s) for s in g['steps'])
                ax.text(a[0]+0.13, a[1]+0.05, f"B{gi}[{step_str}]",
                        fontsize=8, color=gc, fontweight='bold', zorder=26)

    # TCP 目标 (统一为s=200步专属颜色星，带黑色细边框)
    for k in range(n_steps):
        tx, ty = tcp_poses[k][0], tcp_poses[k][1]
        sc = STEP_COLORS[k % len(STEP_COLORS)]
        ax.scatter(tx, ty, marker='*', color=sc, s=200,
                   edgecolors='black', linewidth=1.0, zorder=15)
        ax.text(tx + 0.04, ty - 0.06, f'T{k}', fontsize=8, color=sc, fontweight='bold')

    J = grid_info.get('J', '?')
    xy_cells = len(xy_step_count)
    multi = sum(1 for count in xy_step_count.values() if count > 1)
    yaw_res = grid_info.get('yaw_grid_deg', None)
    yaw_txt = f', yaw_res={yaw_res}deg' if yaw_res is not None else ''
    ax.set_title(
        f"Global XY Coverage: {xy_cells} cells ({multi} shared), "
        f"from {J} pose states\n"
        f"grid_res={grid_res}m{yaw_txt}, max same-yaw step coverage per XY",
        fontsize=12)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.grid(True, linestyle=':')
    ax.axis('equal')

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        print(f"全局网格地图已保存: {save_path}")
    plt.show()


# ==========================================================================
# 4. 网格化评分地图 (图3)
# ==========================================================================
def plot_grid_score_maps(grid_step_data, grid_info, tcp_poses, obstacles,
                          best_path=None, save_path=None):
    """
    绘制网格合并后每步的候选格子分布 + 评分热力图。
    每个格子用方块表示，颜色按 score 着色。
    """
    n_steps = len(tcp_poses)
    grid_res = grid_info.get('grid_res', 0.05)
    n_cols = 3
    n_rows = (n_steps + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    axes = axes.flatten()

    for k in range(n_steps):
        ax_k = axes[k]
        _draw_obstacles(ax_k, obstacles, label_first=(k == 0))

        scores = grid_step_data[k]['scores']
        cell_keys = grid_step_data[k].get('cell_keys', [])
        xy_scores = {}
        for cell_key, score in zip(cell_keys, scores):
            xy_key = (cell_key[0], cell_key[1])
            xy_scores[xy_key] = max(xy_scores.get(xy_key, -np.inf), score)
        n_cells = len(xy_scores)

        if n_cells > 0:
            plotted_scores = np.asarray(list(xy_scores.values()))
            s_min, s_max = plotted_scores.min(), plotted_scores.max()
            s_norm = Normalize(vmin=s_min, vmax=s_max)

            # One rectangle per XY cell; color is the best score over all yaw bins.
            for (ci, cj), score in xy_scores.items():
                cx, cy = ci * grid_res, cj * grid_res
                rect = plt.Rectangle((cx, cy), grid_res, grid_res,
                                     facecolor=cm.viridis(s_norm(score)),
                                     edgecolor='gray', linewidth=0.3, alpha=1.0)
                ax_k.add_patch(rect)

            # 颜色条 (用 ScalarMappable 正确显示)
            sm_k = plt.cm.ScalarMappable(cmap='viridis', norm=s_norm)
            plt.colorbar(sm_k, ax=ax_k, shrink=0.8).set_label('Score')

        # 最优选择标记 (统一为s=50，带黑色粗边框)
        if best_path is not None:
            ax_k.scatter(best_path[k, 0], best_path[k, 1], color=STEP_COLORS[k], marker='o',
                         s=50, edgecolors='black', linewidth=1.5, zorder=20, label='Selected')

        # TCP 目标 (统一为s=200步专属颜色星，带黑色细边框)
        tx, ty = tcp_poses[k][0], tcp_poses[k][1]
        ax_k.scatter(tx, ty, marker='*', color=STEP_COLORS[k], s=200,
                     edgecolors='black', linewidth=1.0, zorder=15)

        ax_k.set_title(f"Step {k}: {n_cells} XY cells (max score over yaw)")
        ax_k.set_xlabel("X (m)"); ax_k.set_ylabel("Y (m)")
        ax_k.axis('equal')
        ax_k.grid(True, linestyle=':')

    for j in range(n_steps, len(axes)):
        axes[j].axis('off')

    J = grid_info.get('J', '?')
    fig.suptitle(f"Grid Score Map (grid_res={grid_res}m, {J} total cells)", fontsize=14)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        print(f"网格评分地图已保存: {save_path}")
    plt.show()


# ==========================================================================
# 5. XY position with yaw-sector scores (Figure 6)
# ==========================================================================
def plot_yaw_sector_score_maps(grid_step_data, grid_info, tcp_poses, obstacles,
                               best_indices=None, save_path=None):
    """Plot each XY cell as a circle whose colored sectors encode yaw scores."""
    n_steps = len(tcp_poses)
    grid_res = grid_info.get('grid_res', 0.05)
    yaw_res_deg = float(grid_info.get('yaw_grid_deg', 10.0))
    radius = 0.46 * grid_res

    all_scores = [np.asarray(sd['scores']) for sd in grid_step_data
                  if len(sd['scores']) > 0]
    if all_scores:
        score_min = min(float(scores.min()) for scores in all_scores)
        score_max = max(float(scores.max()) for scores in all_scores)
    else:
        score_min, score_max = 0.0, 1.0
    if score_max <= score_min:
        score_max = score_min + 1e-12
    score_norm = Normalize(vmin=score_min, vmax=score_max)
    yaw_score_cmap = 'coolwarm'

    n_cols = 3
    n_rows = (n_steps + n_cols - 1) // n_cols
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows),
        constrained_layout=True)
    axes = np.asarray(axes).reshape(-1)

    for k in range(n_steps):
        ax_k = axes[k]
        cell_keys = grid_step_data[k].get('cell_keys', [])
        scores = np.asarray(grid_step_data[k]['scores'])
        xy_keys = sorted({(int(key[0]), int(key[1])) for key in cell_keys})

        backgrounds = [
            Circle(((ci + 0.5) * grid_res, (cj + 0.5) * grid_res), radius)
            for ci, cj in xy_keys
        ]
        if backgrounds:
            ax_k.add_collection(PatchCollection(
                backgrounds, facecolor='#ffffff', edgecolor='#b8b8b8',
                linewidth=0.18, zorder=1))

        sectors = []
        sector_scores = []
        for key, score in zip(cell_keys, scores):
            ci, cj, yaw_bin = (int(key[0]), int(key[1]), int(key[2]))
            center = ((ci + 0.5) * grid_res, (cj + 0.5) * grid_res)
            theta1 = -180.0 + yaw_bin * yaw_res_deg
            sectors.append(Wedge(
                center, radius, theta1, theta1 + yaw_res_deg))
            sector_scores.append(score)

        if sectors:
            sector_collection = PatchCollection(
                sectors, cmap=yaw_score_cmap, norm=score_norm,
                edgecolor='white', linewidth=0.12, zorder=3)
            sector_collection.set_array(np.asarray(sector_scores))
            ax_k.add_collection(sector_collection)

        _draw_obstacles(ax_k, obstacles, label_first=(k == 0))

        if best_indices is not None:
            selected_index = int(best_indices[k])
            selected_key = cell_keys[selected_index]
            selected_center = np.array([
                (selected_key[0] + 0.5) * grid_res,
                (selected_key[1] + 0.5) * grid_res,
            ])
            selected_yaw = float(grid_step_data[k]['base_yaws'][selected_index])
            direction = np.array([np.cos(selected_yaw), np.sin(selected_yaw)])
            ax_k.add_patch(Circle(
                selected_center, radius * 1.12, fill=False,
                edgecolor=STEP_COLORS[k % len(STEP_COLORS)],
                linewidth=1.8, zorder=20))
            ax_k.arrow(
                selected_center[0], selected_center[1],
                direction[0] * radius * 1.65,
                direction[1] * radius * 1.65,
                width=radius * 0.10, head_width=radius * 0.42,
                head_length=radius * 0.35, length_includes_head=True,
                facecolor=STEP_COLORS[k % len(STEP_COLORS)],
                edgecolor='black', linewidth=0.45, zorder=21)

        tx, ty = tcp_poses[k][0], tcp_poses[k][1]
        ax_k.scatter(
            tx, ty, marker='*', color=STEP_COLORS[k % len(STEP_COLORS)],
            s=150, edgecolors='black', linewidth=0.9, zorder=22)

        ax_k.set_title(
            f"Step {k}: {len(xy_keys)} XY circles, {len(cell_keys)} pose sectors")
        ax_k.set_xlabel("X (m)")
        ax_k.set_ylabel("Y (m)")
        ax_k.axis('equal')
        ax_k.grid(True, linestyle=':', linewidth=0.6)

    for j in range(n_steps, len(axes)):
        axes[j].axis('off')

    scalar_map = plt.cm.ScalarMappable(cmap=yaw_score_cmap, norm=score_norm)
    scalar_map.set_array([])
    fig.colorbar(
        scalar_map, ax=axes[:n_steps].tolist(), shrink=0.82,
        label='Candidate score (global scale)')
    fig.suptitle(
        f"Mobile-base Yaw Sectors (circle diameter={2 * radius:.3f}m, "
        f"yaw sector={yaw_res_deg:g}deg)\n"
        "sector angle = world yaw, blue = low score, red = high score, "
        "blank = infeasible",
        fontsize=14)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=220)
        print(f"Yaw扇区评分地图已保存: {save_path}")
    plt.show()


# ==========================================================================
# 6. 逐步累积代价地图 (图4)
# ==========================================================================
def plot_cost_maps(dp_table, step_data, best_path, tcp_poses, obstacles,
                    weights, save_path=None):
    """
    绘制 Viterbi 每步的累积代价分布地图，colorbar 用 ScalarMappable 统一显示。
    """
    n_steps = len(tcp_poses)
    n_cols = 3
    n_rows = (n_steps + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    axes = axes.flatten()

    for k in range(n_steps):
        ax_k = axes[k]
        _draw_obstacles(ax_k, obstacles, label_first=(k == 0))

        # 候选点代价着色
        costs_k = dp_table[k]
        c_min, c_max = costs_k.min(), costs_k.max()
        c_norm = Normalize(vmin=c_min, vmax=c_max)

        ax_k.scatter(step_data[k]['bases'][:, 0],
                     step_data[k]['bases'][:, 1],
                     c=costs_k, cmap='viridis', s=10, alpha=1.0)

        # 颜色条 (ScalarMappable 统一)
        sm_k = plt.cm.ScalarMappable(cmap='viridis', norm=c_norm)
        plt.colorbar(sm_k, ax=ax_k, shrink=0.8).set_label('Accumulated Cost')

        # 最优选择 (统一为s=50，带黑色粗边框)
        ax_k.scatter(best_path[k, 0], best_path[k, 1], color=STEP_COLORS[k], marker='o',
                     s=50, edgecolors='black', linewidth=1.5, zorder=20, label='Selected')

        # TCP 目标点 + 朝向箭头 (统一为s=200步专属颜色星和专属朝向箭头，带黑色细边框)
        tcp_x, tcp_y = tcp_poses[k][0], tcp_poses[k][1]
        ax_k.scatter(tcp_x, tcp_y, marker='*', color=STEP_COLORS[k],
                     s=200, edgecolors='black', linewidth=1.0, zorder=11)
        rot_k = Rotation.from_euler('xyz', tcp_poses[k][3:], degrees=True)
        z_proj_k = rot_k.apply([0, 0, 1])
        arrow_k = FancyArrow(tcp_x, tcp_y, z_proj_k[0], z_proj_k[1],
                              width=0.025, head_width=0.09, head_length=0.06,
                              length_includes_head=True,
                              facecolor=STEP_COLORS[k], edgecolor='black',
                              linewidth=1.0, zorder=14)
        ax_k.add_patch(arrow_k)

        ax_k.set_title(f"Step {k} Cost Map")
        ax_k.set_xlabel("X (m)"); ax_k.set_ylabel("Y (m)")
        ax_k.axis('equal')
        ax_k.grid(True, linestyle=':')

    for j in range(n_steps, len(axes)):
        axes[j].axis('off')

    fig.suptitle(
        f"Viterbi Cost Distribution: 5-Factor Weighted Cost\nWeights: {weights}",
        fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        print(f"代价地图已保存: {save_path}")
    plt.show()


def plot_query_filter_diagnostics(step_diagnostics, tcp_poses, obstacles,
                                  save_path=None):
    """Plot the online query funnel in mobile-base XY coordinates."""
    n_steps = len(step_diagnostics)
    ncols = min(3, n_steps)
    nrows = int(np.ceil(n_steps / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows),
                             squeeze=False)
    axes = axes.ravel()

    layers = [
        ("height_pass", "Height-compatible", "#b8bec7", ".", 5, 0.20),
        ("arm_collision", "Arm-obstacle rejected", "#e58b2a", "x", 14, 0.65),
        ("platform_collision", "Platform-obstacle rejected", "#d62728", "x", 18, 0.75),
        ("valid", "Final valid base", "#238b45", ".", 9, 0.75),
    ]

    for step_index, diagnostic in enumerate(step_diagnostics):
        ax = axes[step_index]
        _draw_obstacles(ax, obstacles, label_first=(step_index == 0))

        for key, label, color, marker, size, alpha in layers:
            points = diagnostic.get(key, np.zeros((0, 3)))
            if len(points):
                ax.scatter(points[:, 0], points[:, 1], s=size, marker=marker,
                           color=color, alpha=alpha, linewidths=0.5,
                           label=label if step_index == 0 else None)

        tcp_x, tcp_y = tcp_poses[step_index][0], tcp_poses[step_index][1]
        ax.scatter(tcp_x, tcp_y, marker='*', s=180,
                   color=STEP_COLORS[step_index % len(STEP_COLORS)],
                   edgecolors='black', linewidth=1.0, zorder=20,
                   label='TCP' if step_index == 0 else None)

        counts = diagnostic["counts"]
        upright_rejected = counts["height"] - counts["upright"]
        arm_rejected = counts["upright"] - counts["arm_clear"]
        platform_rejected = counts["arm_clear"] - counts["platform_clear"]
        ax.set_title(
            f"Step {step_index}: H {counts['height']:,} -> "
            f"U {counts['upright']:,} -> A {counts['arm_clear']:,} -> "
            f"P {counts['platform_clear']:,}\n"
            f"Rejected: upright {upright_rejected:,}, "
            f"arm {arm_rejected:,}, platform {platform_rejected:,}",
            fontsize=9)
        ax.set_xlabel("Mobile base B: X (m)")
        ax.set_ylabel("Mobile base B: Y (m)")
        ax.axis('equal')
        ax.grid(True, linestyle=':', alpha=0.6)

    for index in range(n_steps, len(axes)):
        axes[index].axis('off')

    axes[0].legend(loc='best', fontsize='small')
    fig.suptitle(
        "Online iDRM Query Funnel (XY projection; yaw is not shown)\n"
        "H=height, U=upright, A=arm clear, P=platform clear",
        fontsize=14, y=0.99)
    plt.tight_layout(rect=[0, 0.02, 1, 0.88], h_pad=2.0, w_pad=1.2)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=180, bbox_inches='tight')
        print(f"Query filter diagnostic saved: {save_path}")
    plt.show()
