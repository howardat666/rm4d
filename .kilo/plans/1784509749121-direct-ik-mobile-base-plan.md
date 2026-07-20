# 直接 IK 求解的 TCP→底座规划（ik2/）

## 目标
在仓库根新建 `ik2/` 文件夹，去掉 py2 的离线 iDRM 数据包依赖，**对每个 TCP 直接在线 IK 求解**，并过滤全部碰撞与底座约束，最终复用 py2 的 Viterbi DP 与全套可视化，产出和 py2 一致的 5 张图 + FK 校验。

## 已确认的设计决策
1. **底座搜索空间**：对每个 TCP 做 (x,y) 网格 × 多个底座 yaw（twist）离散扫描，与 py2 `run_online.py` 的 twist 循环一致。
2. **碰撞过滤（全部需要）**：
   - 机械臂自碰撞 `robot.in_self_collision()`
   - 机械臂-障碍物碰撞 `sim.bodies_in_collision(robot_id, obs_id)`
   - 底盘-障碍物碰撞（yaw 感知 AABB）：复用 `utils.math_utils.mobile_platform_collision_mask`
   - 底座高度约束（Z≈0）与直立对齐约束（upright dot ≥ `UPRIGHT_THRESHOLD`）
   - 关节限位（来自 config `FRANKA_Q_MIN/MAX`）
3. **可视化**：复用 py2 的 `global_grid_merge` → `ViterbiPlanner.solve` → `extract_merge_groups` → `plot_*` 全套（5 张图）。
4. **代码位置**：新建 `ik2/`，复用 py2 的 `config.py`、`utils/visualization.py`、`online/planner.py`、`utils/math_utils.py`、场景配置。
5. **场景配置**：复用 py2 `run_online.py` 的 `TCP_POSES_CONFIG`、`OBSTACLES_CONFIG`、`START_BASE_CONFIG`。

## 复用前提（已核实）
- `rm4d/robots/franka.py`（baseline 分支）：`_read_urdf_joint_layout`、`_do_inverse_kinematics`、`in_self_collision`（`getClosestPoints` + 排除父子/祖父子对）、`get_jacobian` 均可用。
- `rm4d/robots/base.py`：`reset_joint_pos`、`joint_pos`、`forward_kinematics`、`inverse_kinematics`、`get_random_joint_config`、`joint_limits`、`in_self_collision`、`in_collision`(=self only) 可用。
- `rm4d/robots/simulator.py`：`bodies_in_collision`、`Simulator(with_gui=False)` 可用。
- `utils/math_utils.py`：`mobile_platform_collision_mask`、`mobile_pose_to_arm_pose`、`arm_poses_to_mobile_poses`、`get_base_to_arm_tf`、`calculate_metrics` 可用。
- `online/planner.py`：`ViterbiPlanner`、`compute_advanced_costs`、`global_grid_merge`、`extract_merge_groups`、`print_path_details` 可用（不依赖 iDRM 加载）。
- `utils/visualization.py`：纯 matplotlib，无外部依赖可直接复用。

## 文件结构
```
ik2/
  __init__.py
  direct_ik.py        # 核心：直接 IK 候选生成 + 过滤链
  run_direct_ik.py    # 入口：场景 → 候选 → 合并 → Viterbi → 可视化
```
通过 `sys.path.insert(0, <repo>/py2)` 复用 py2 模块；`ik2` 自身不复制 config/visualization/planner。

## 实现步骤

### 1. `ik2/direct_ik.py`
- `solve_tcp_direct_ik(tcp_pose, obstacles, config, robot, sim, obs_ids)`：
  - 输入 `tcp_pose=[x,y,z,roll, pitch, yaw]`（degree），构造 `T_W_TCP`。
  - 网格：基于 `config.X_RANGE`/`Z_RANGE` 与 `config.VOXEL_RES`（或单独 `IK_GRID_RES`）生成地面 (x,y) 网格；对每个网格点 + `range(0, BASE_SWEEP_PERIOD_DEG, TWIST_STEP)` 的 yaw 生成底座姿态 `T_WB=(x,y,0,yaw)`。
  - 对每个底座：用 `mobile_pose_to_arm_pose` 得到 arm-base 世界位姿，把机器人 `resetBasePositionAndOrientation` 到该位姿；调用 `robot._do_inverse_kinematics(tcp_pos, tcp_quat, start_q, rest_q, 150, 1e-4)`（多 trial：orig/home/random），取关节解。
  - **过滤链**（任一不通过则丢弃该候选）：
    1. `joints_within_limits(q)`（config 关节限位）
    2. `forward_kinematics(q)` 位置误差 < `IK_THRESHOLD`(0.03m) 且 z 轴姿态误差 < 5°
    3. `robot.in_self_collision()` 为 False
    4. `bodies_in_collision(robot_id, obs_id)` 对全部障碍为 False
    5. `mobile_platform_collision_mask([base_pos],[base_quat], obstacles, config)` 为 False（yaw 感知）
    6. 底座 Z≈0（`BASE_Z_TOLERANCE`）且 upright dot ≥ `UPRIGHT_THRESHOLD`（用 `BASE_TO_ARM_TRANSLATION` 方向或底座 Z 轴与世界 Z 的点积）
  - **打分**：`calculate_metrics(robot, joint_limits)` 得到 manipulability；`scores` 用与 py2 一致的组合或复用 `compute_advanced_costs` 得 `limit_costs`/`obs_costs`。至少需要输出字段：`bases(K,3)`、`base_quats(K,4)`、`base_yaws(K,)`、`joints(K,7)`、`scores(K,)`、`limit_costs(K,)`、`obs_costs(K,)`。
  - 返回单个 TCP 的候选 dict（与 py2 `step_data_raw` 元素同构）。
- 可选 `solve_all_tcps(tcp_poses, obstacles, config)`，返回 `step_data_raw` 列表。

### 2. `ik2/run_direct_ik.py`
- 复制 py2 `run_online.py` 的 `TCP_POSES_CONFIG`/`OBSTACLES_CONFIG`/`START_BASE_CONFIG`。
- 入口 `main()`：
  1. 创建 `Simulator(with_gui=False)` + `Franka(simulator=sim)`，按 `OBSTACLES_CONFIG` 加载障碍 body（复用 py2 的 GEOM_BOX 创建逻辑）。
  2. 对每个 TCP 调用 `direct_ik.solve_tcp_direct_ik` 生成 `step_data_raw`（每步打印候选数；无候选则报错退出）。
  3. `global_grid_merge(step_data_raw, config)` → `grid_step_data, grid_info`。
  4. `ViterbiPlanner(config).solve(grid_step_data, start_base=START_BASE_CONFIG)` → `best_path, best_joints, total_cost, dp_table, best_indices, gnorms`。
  5. `extract_merge_groups(grid_step_data, best_indices)` → `groups`。
  6. `print_path_details(...)` 打印路径。
  7. `plot_viterbi_result` / `plot_global_grid_map` / `plot_grid_score_maps` / `plot_cost_maps` / `plot_yaw_sector_score_maps` 输出到 `ik2/output/pic/`（复用 py2 文件名前缀 `1_`~`6_`）。
  8. 复用 py2 `_run_fk_debug` 做最终 FK 校验（候选已是 IK 解，可跳过 `verify_shared_positions`，或保留为可选校验）。
- 处理 `sys.path`：确保 `py2` 与仓库根在 path 中，使 `import config`、`from utils.visualization import ...`、`from online.planner import ...` 可用。

### 3. 输出目录
- 在 `ik2/` 下创建 `output/pic/`（或复用 `config.PIC_DIR` 的相邻目录，建议 `ik2/output/pic` 避免与 py2 混淆）。

## 风险与注意
- 直接 IK 对「每 TCP × 网格点 × twist × 多 trial」都要跑 IK+碰撞检测，计算量大于查表，但网格范围小（X 0~0.95, Z -0.5~1.35, 0.03 分辨率）、twist 步长 5° 可接受；可加进度打印。
- `robot.inverse_kinematics`（base.py）自带 `in_collision()` 检查，但 baseline 已将其改为仅 self-collision 且不计地面，故 arm-vs-obstacle、platform、height/upright 必须在 direct_ik 中自行补充（不要用 `robot.inverse_kinematics` 的碰撞检查替代，需显式调用各过滤）。
- py2 当前分支 `origin/agent-baseline` 才是已实现版本，实现时应基于该分支代码（py2 模块与 rm4d）工作。

## 验证
- 在 baseline 分支环境运行 `python ik2/run_direct_ik.py`，确认：
  - 每个 TCP 生成非空候选集；
  - 输出 5 张图到 `ik2/output/pic/`；
  - `_run_fk_debug` 显示每个 step 位置误差 < 30mm、z 误差 < 5°；
  - 与 py2 可视化布局/内容一致（候选来源不同，路径可能不同，但格式一致）。
