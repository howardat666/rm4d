# `py2/` 逆向可达性地图(iDRM)与底座全局规划器

## TCP2base mobile-base pose planning

This module now treats the offline iDRM package as an arm-base-centric candidate generator and performs true mobile-base pose reasoning online.

Core convention:

```text
T_WA = T_WB * T_BA
```

- `W`: world frame.
- `B`: ground frame at the projected center of the four wheel-assembly
  origins; the planned pose is `(x_B, y_B, yaw_B)`.
- `A`: Franka arm-base frame.
- `T_BA`: fixed mount transform from the mobile-base center to the arm base. It is configured by `BASE_TO_ARM_TRANSLATION` and `BASE_TO_ARM_RPY_DEG` in `config.py`.

Pipeline changes:

CAD-backed fixed-height configuration:

- B is the ground frame at the projected center of the four wheel-assembly origins.
- translation(T_BA) = [0.188468, 0.000000, 0.614934] m.
- rotation(T_BA) = identity.
- Offline occupancy contains panda166 arm geometry only.
- Fixed platform components are conservative online collision AABBs.
- The half-plane spatial recovery sweep is 360 degrees. The symmetric gripper
  has a separate 180-degree task-orientation equivalence period; that symmetry
  cannot halve the spatial sweep because `theta+180` produces different mobile
  base placements.

1. Offline sampling uses panda166.urdf and stores arm-only candidates,
   configurations, scores and occupancy. The package must be rebuilt for this
   update because the previous Franka joint/link mapping was incompatible.
2. Online `iDRM.query()` first recovers arm-base candidates `T_WA`, converts them to real mobile-base poses `T_WB`, and returns mobile-base positions/quaternions.
3. Platform collision filtering is yaw-aware. Conservative mobile-base-frame boxes from `MOBILE_BASE_COLLISION_BOXES` are transformed by each candidate yaw and checked against world AABB obstacles.
4. Global merging and Viterbi now use `(x, y, yaw_bin)` pose cells instead of only `(x, y)` cells. `YAW_GRID_DEG` controls the yaw bin size, and `YAW_COST_WEIGHT` penalizes large base yaw changes.
5. FK/IK verification converts the selected mobile-base pose back to the arm-base pose through `T_WB * T_BA` before placing the Franka model.
6. Each arm-base candidate is expanded online through the first-joint symmetry
   `yaw_B' = yaw_B + delta`, `q1' = q1 - delta`. Because the arm is offset from
   the platform center, every expanded yaw recomputes
   `p_B' = p_A - Rz(yaw_B') * t_BA` and reruns platform collision filtering.
   All seven Franka joint limits are enforced during this expansion.
7. Yaw expansion produces tens of thousands of pose states per step. Small
   state sets retain exact all-to-all Viterbi transitions; large sets use a
   nearest-pose transition graph and always retain exact shared-cell edges.
8. If final FK/IK or URDF collision verification fails, the selected state is
   removed together with its full q1/yaw-equivalent family, and planning is
   repeated instead of returning it as a valid result.
9. PyBullet can occasionally return IK values outside the supplied URDF joint
   limits. New samples reject those values immediately, and the package builder
   filters them again before scoring. Existing incremental sampling caches can
   be reused: rebuilding the package removes invalid cached hits without
   recomputing every grid point.
10. Clean packages carry `joint_limits_validated=true`. The online loader
    requires this marker and therefore only checks q1 after q1/yaw expansion;
    q2-q7 are trusted from the validated package. Exact online IK retries still
    enforce all seven limits because they create new configurations.

Current modeling assumptions:

- `OFFLINE_MODEL_ID` is stored in the raw cache and final PKL/NPZ packages.
  Mismatched raw caches are ignored and mismatched online packages are rejected.
- The current platform AABBs check platform-versus-environment collision only.
  Arm-versus-platform internal collision is not yet certified because the
  conservative boxes include mounting/contact regions and would create false
  positives without per-component collision meshes or exclusion regions.

- The lift linkage is fixed at the CAD height and represented online by a
  conservative box in `MOBILE_BASE_COLLISION_BOXES`.
- The gripper is treated as a symmetric two-finger gripper, so wrist roll is handled as a task-equivalence freedom rather than a strict full 360-degree orientation requirement.
- Continuous mobile-base path planning between selected poses is still outside the current scope.
- Platform geometry currently uses conservative component AABBs rather than
  exact mesh voxelization.
- `Z_RANGE` is `[-0.50, 1.35] m`. Grids are anchored to integer multiples of
  the resolution, so at `0.03 m` the actual sampled range is
  `[-0.48, 1.35] m`. A corrected panda166 scan still found IK solutions at
  `z=-0.42 m`; the previous `-0.15 m` lower bound truncated the workspace.
- `UPRIGHT_TOLERANCE_DEG=10` is a coarse candidate-generation tolerance matched
  to 400 Fibonacci directions. It is not permission for the physical base to
  tilt: returned base poses are projected to `(x,y,yaw)`, and selected poses are
  rechecked with exact FK/IK.

Rebuild order for this model revision:

```bash
python py2/run_offline.py
python py2/run_online.py
```

To inspect why apparently reachable mobile-base regions disappear, run:

```bash
python py2/debug_query_filters.py
```

This generates `5_query_filter_diagnostics.png` in mobile-base frame B. It
shows height-compatible candidates as context, followed by arm-obstacle voxel
rejections, platform-AABB rejections, and final candidates for every TCP step.
The panel counts retain the upright stage even though its redundant point layer
is hidden. Obstacles use a black outline so candidate points cannot hide them.
The figure is an XY projection and does not display yaw.

`2_global_grid_map.png` collapses the `(x,y,yaw)` planner table to XY by showing
the maximum number of steps covered by one common yaw at each XY cell. It does
not merge steps that require different yaws. `3_grid_score_maps.png` instead
shows the maximum candidate score over all feasible yaw bins at each XY cell.
`6_yaw_sector_score_maps.png` preserves the yaw dimension visually: each XY
cell is a circle, each colored sector is one feasible yaw bin, sector angle is
world-frame mobile-base yaw, and sector color is the candidate score on a
single global blue-to-red scale (blue is low, red is high). Blank sectors are infeasible; the outlined circle
and arrow identify the selected pose and its yaw.

Do not reuse a legacy `idrm_3d.pkl` or `idrm_3d.npz`. The online loader now
requires model metadata `franka-panda166-arm-only-v2` and fails explicitly if
the package was generated by the previous joint/link mapping.

To adapt the model to the physical platform, update only `config.py` first:

```python
BASE_TO_ARM_TRANSLATION = np.array([0.188468, 0.0, 0.614934], dtype=float)
BASE_TO_ARM_RPY_DEG = np.array([0.0, 0.0, 0.0], dtype=float)
BASE_SWEEP_PERIOD_DEG = 360
GRIPPER_SYMMETRY_PERIOD_DEG = 180
MOBILE_BASE_COLLISION_BOXES = [
    {"name": "chassis", "min": [...], "max": [...]},
    {"name": "controller", "min": [...], "max": [...]},
    {"name": "battery", "min": [...], "max": [...]},
]
```


本模块基于 **RM4D (ICRA 2025)** 可达性降维思想，实现了完整的**离线半平面采样**与**在线漏斗剪枝 + 跨 Step 全局网格合并 Viterbi 规划**算法，用于解决移动机器人在连续操作任务中的最优底座定位与运动平滑问题。

---

## 目录
1. [快速开始](#1-快速开始)
2. [代码库架构说明](#2-代码库架构说明)
3. [离线数据生成流水线 (Offline Pipeline)](#3-离线数据生成流水线-offline-pipeline)
4. [在线轨迹规划流水线 (Online Pipeline)](#4-在线轨迹规划流水线-online-pipeline)
5. [配置参数指南 (`config.py`)](#5-配置参数指南-configpy)
6. [查询诊断](#6-查询诊断)

---

## 1. 快速开始

### 运行环境
本模块运行依赖名为 `rm4d` 的 conda 虚拟环境。请在开始前激活环境：
```bash
conda activate rm4d
```

### 离线建库与数据生成
运行离线采样脚本以生成数据包。该过程包括多方向 IK 采样、灵巧度评分、机器人本体骨架体素化以及最终的碰撞压缩矩阵打包：
```bash
python py2/run_offline.py
```
*注：生成的离线数据包将保存在 `py2/output/pkl/` 目录下。*

### 在线规划寻优与验证
执行多步决策场景下的在线规划，流程涵盖 iDRM 高速查询与过滤、跨步网格合并、Viterbi DP 最优路径搜索、底座共享组压缩、FK/IK 运动学可达性验证及诊断图渲染输出：
```bash
python py2/run_online.py
```
*注：可视化图片将输出在 `py2/output/pic/` 目录下。*

---

## 2. 代码库架构说明

```text
py2/
├── config.py                  # 全局配置中心 (管理采样、Viterbi 权重及路径参数)
├── run_offline.py             # 离线建库主入口 (一键生成离线数据包)
├── run_online.py              # 在线规划主入口 (查询 → DP 求解 → 物理验证 → 可视化)
├── offline/                   # 离线建库模块
│   ├── sampler.py             # 半平面多方向 IK 采样与连杆骨架体素化
│   └── builder.py             # 评分动态归一化、有序哈希提取与 CSC 碰撞矩阵构建
├── online/                    # 在线规划模块
│   ├── idrm.py                # iDRM 漏斗式极速剪枝查询引擎 (基于 Block AABB & CSC 列检索)
│   └── planner.py             # 跨 Step 全局网格合并、Viterbi DP 规划器与 FK/IK 优先验证
├── utils/                     # 辅助工具包
│   ├── math_utils.py          # 斐波那契球采样、正逆运动学解析及 Skeleton Raytracing
│   └── visualization.py       # 规划结果、评分、代价与 yaw 扇形图可视化
├── debug_query_filters.py     # 在线查询逐级过滤诊断图
└── output/                    # 数据及可视化输出目录
    ├── pkl/                   # 生成的离线数据包
    └── pic/                   # 算法运行输出的规划与诊断图
```

---

## 3. 离线数据生成流水线 (Offline Pipeline)

离线阶段核心任务是通过高吞吐计算构建逆向可达性地图，其处理流程如下：
1. **半平面采样**：在 $Y = 0.5\text{m}$ 切面上执行网格采样，并在每个网格点利用斐波那契球生成均匀分布的 3D 姿态（默认 200 个），调用 PyBullet 物理引擎进行逆运动学（IK）求解。
2. **多目标灵巧评分**：提取采样解的特征，计算其操作度评分（Manipulability）、关节物理限位裕度（Limit Margin）、雅可比矩阵条件数（Condition Number）以及可达方向密度（Reach Density），通过动态全局归一化算法（基于网格点平均值的最大值）计算得到最终的 Composite Score。
3. **骨架线膨胀体素化**：使用 Skeleton Raytracing（带连杆半径加粗的 Bresenham 空间插值算法）对机械臂本体构型进行高速空间光栅化，建立离线体素点集。
4. **碰撞稀疏矩阵构建**：对体素坐标进行三维哈希压缩，去除冗余项，映射为稀疏矩阵的行索引，最终构建 $164,922 \text{ (体素)} \times 387,398 \text{ (样本)}$ 的高维稀疏碰撞布尔矩阵。

---

## 4. 在线轨迹规划流水线 (Online Pipeline)

在线阶段针对给定的多步 TCP 目标位姿与静态障碍物环境，执行极速避障过滤与全局最优路径搜索：
1. **iDRM 漏斗剪枝过滤 (Funnel Pruning)**：
   * **第 1 层：Block AABB 粗过滤**：离线将样本划分为 $8 \times 8 \times 8 = 512$ 个方块。在线对各方块边界做 Z 轴快速旋转投影，直接剔除约 $95\%$ 不在地面附近的方块样本，将计算量从 38.7 万点压降到 2 万点。
   * **第 2 层：精细高度与半径筛检**：结合当前 TCP 世界坐标高度 $z_t$，动态剔除由于“高度差吃掉物理臂长”导致无法触地或拉伸过度的不合理样本。
   * **第 3 层：直立性对齐检测**：利用高效的一维点积判断底座直立状态，剔除 $99.8\%$ 的非水平底座，使幸存样本降至数十个（若为不可行朝向则直接早剪枝退出）。
   * **第 4 层：Lazy 避障碰撞过滤**：仅针对存活的极少数样本，利用 **CSC 列压缩稀疏矩阵** 的指针偏移量，直接读取当前底座可能碰撞的体素行号，在 microsecond 级内完成与障碍物 Mask 的查表求交。
2. **跨 Step 全局网格合并**：把每一拍的所有候选点投射至同一张 2D 栅格，每个格子保留各步的最优解，建立跨步共享的底盘网格。
3. **Viterbi DP 路径寻优**：引入同格子停留奖励（`STAY_BONUS = 0.5`）以及包含底座转移距离、关节空间平滑度、操作度、关节限位势场及障碍物指数势场的 5 维代价函数模型。小规模状态集使用全连接精确 Viterbi；q1/yaw 展开后的大规模状态集使用近邻稀疏转移图，因此是受控近似而不是严格的全连接全局最优。
4. **共享底座验证与回退**：对共享组在锚点处进行 FK 可达性验证。若不满足则以原始角为初值进行 1 次快速 IK 重试（避免盲目遍历 12 个朝向的巨大开销）。若仍失败，则将其进行拆分回退到原始底座位置。

---

## 5. 配置参数指南 (`config.py`)

全局核心参数定义在 `py2/config.py` 中，关键参数说明如下：
* **`X_RANGE = [0.0, 0.95]`**：半平面采样及在线查询的 X 轴径向距离范围（米）。（已根据 1mm 二分精确扫描测得的 `[0.0, 0.9321]` 真实水平可达极限，收紧至 `[0.0, 0.95]` 以免冗余采样）。
* **`Z_RANGE = [-0.15, 1.35]`**：半平面采样及在线查询 of Z 轴高度范围（米）。（已根据 1mm 二分精确扫描测得的真实高度范围 `[-0.1232, 1.3352]`，将 Z 下限从 `-0.5` 收紧至 `-0.15` 以避免不可达空间的耗时探测，同时将上限从 `1.3` 调整至 `1.35` 以防漏掉顶部的可达解）。
* **`VOXEL_RES = 0.03`**：碰撞体素分辨率，推荐设为 $0.03\text{m}$。
* **`TWIST_STEP = 5`**：在线 TCP twist 自旋角度步长（度），用于生成初始 arm-base 种子；它不替代 q1/base-yaw 等价展开。
* **`BASE_YAW_EXPANSION_STEP_DEG = 10`**：底盘 yaw 与 Franka q1 反向补偿展开的角度分辨率。
* **`SPARSE_VITERBI_NEIGHBORS = 64`**：大规模 yaw 展开状态中，每个当前状态连接的上一 step 近邻数。
* **`CLUSTER_GRID_RES = 0.05`**：全局网格化聚类合并的分辨率（米）。
* **`STAY_BONUS = 0.5`**：相邻两步底座保持在相同网格（不移动）时的代价值奖励。
* **`VITERBI_WEIGHTS`**：路径规划代价项权重分配，默认底盘位移权重为 2.0，关节平滑为 1.0，灵巧动作为 -3.0，关节限位势场为 1.0，避障势场为 1.5。

---

## 6. 查询诊断

运行 `python py2/debug_query_filters.py` 可生成逐级过滤诊断图，用于区分高度约束、机械臂障碍物碰撞和移动平台包络碰撞造成的候选损失。实际性能应在目标硬件、目标离线包和目标障碍物密度下重新测量。

---

## 7. 相关工作对比与 Baseline 评估指南

若需将本方法（基于 RM4D 降维的 iDRM 漏斗剪枝 + Viterbi 规划器）与其他主流学术方案进行对比分析，建议采用以下基准对比框架：

### 7.1 核心对比维度与学术分类

| 学术分类 | 代表性方法 / 论文 | 核心思想 | 优势 | 本项目的对比点 / 劣势 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 经典网格法 (Grid-based IRM)** | *Vahrenkamp et al. (ICRA 2013)* | 离线建立高维均匀网格的逆向可达性地图，在线通过空间重叠度和灵巧评分查找底座。 | 物理意义明确，易于理解与实现。 | 存在高维空间网格的“维度灾难”；在线避障需要实时进行复杂的 3D 碰撞检测。 |
| **2. 优化驱动法 (Optimization-based)** | *TrajOpt / CHOMP / SNOPT* | 将底座路径与手臂运动学耦合，在连续配置空间下利用非线性优化/轨迹优化直接求解。 | 轨迹极其平滑，不受网格分辨率限制，避障过渡自然。 | 容易陷入局部最优解；在线计算极其耗时（秒级），不适合高频响应场景。 |
| **3. 神经网络隐式表征 (Neural RM)** | *Prior et al. (L-RA 2022)* | 利用 MLP 或类似 NeRF 的结构隐式拟合可达空间与灵巧度评分。 | 存储空间极小（只需保存网络参数，通常仅几 MB），查询速度快。 | 缺乏硬性的物理运动学与碰撞安全边界保证，神经网络输出可能存在幻觉，仍需在线回退验证。 |
| **4. 采样/图搜索法 (Sampling-based)** | *Hierarchical RRT* / *A-star* | 在底座的 2D 拓扑空间内进行树状或网格搜索，在节点扩展时调用 IK 验证可达性。 | 全局搜索能力强，对复杂迷宫式障碍物适应性好。 | 搜索效率低，每次节点扩展都要进行昂贵的 IK 求解，且多步连续动作过渡不够平滑。 |

### 7.2 定量评估指标设计 (Quantitative Metrics)

在相同的机器人底盘与机械臂物理参数（如 Franka Emika + Omnidirectional Base）、相同的测试硬件平台（CPU/GPU）以及相同的 TCP 任务点序列下，建议测试并记录以下指标：

1. **计算效率 (Computational Efficiency)**：
   * **离线建库耗时与空间占用**：离线建库时间 (s) 以及最终数据包文件大小 (MB)。
   * **在线单步查询均值 (Single Query Latency, ms)**：评估避障过滤与可达性查询的时间。
   * **多步全局规划总求解耗时 (Total Trajectory Planning Time, s)**：生成多步连续底盘路径和机械臂姿态的总耗时。
2. **规划质量与运动学表现 (Kinematic & Quality Performance)**：
   * **底盘热力图一致度/灵巧度得分 (Manipulability Score, % / Value)**：对比规划出的底座位置处，机械臂平均可达性操作度评分（Manipulability）。
   * **底座路径平滑度与位移代价**：底座在多步操作中移动的总距离（Base Translation Cost）及旋转幅度（Base Rotation Cost）。
   * **关节空间平滑度 (Joint Space Smoothness)**：相邻拍数机械臂关节角度变化的方差或总位移。
3. **成功率与避障安全性 (Success Rates & Obstacle Avoidance)**：
   * **物理 IK 求解成功率 (IK Success Rate, %)**：底座定位后，机械臂实际求解出无碰撞 IK 的成功比率。
   * **多步规划总成功率 (Planning Success Rate, %)**：在给定复杂障碍物场景下，算法能够成功输出一条无碰撞全局路径的概率。
   * **不同静态障碍物体素密度下的性能表现**：随着障碍物密度的增加，规划成功率的退化趋势和计算时间的增长趋势。

### 7.3 推荐开源复现的 Baseline 仓库及复现指南

为降低实验复现的工作量，建议优先选择以下两个在 GitHub 上开源、易于集成且与本项目（基于 Python/PyBullet）环境兼容的方案：

#### 1. Sampling-based Baseline: [pybullet_planning](https://github.com/zt-yang/pybullet_planning)
* **学术定位**：代表传统的“采样/图搜索 + 在线 IK 验证”流派。
* **复现指南**：
  * 该库是一个纯 Python 实现的 PyBullet 规划工具箱，支持直接调用 OMPL 中的 RRT*、BiRRT 等路径规划器。
  * **对接方式**：你可以直接使用该库的运动规划模块，将当前项目的移动底座（3个 active joint：X, Y, Theta）和机械臂关节作为联合配置空间（C-Space），设置与本项目相同的起点和多拍 TCP 目标，通过 RRT* 直接搜索一条无碰撞轨迹。
  * **对比点**：对比 RRT* 规划出一条可行路径所需的耗时（通常在秒级）与本项目 Viterbi DP 毫秒级规划的效率差异，以及轨迹的关节空间平滑度。

#### 2. Reachability Map Baseline: [sampled_reachability_maps](https://github.com/pearl-robot-lab/sampled_reachability_maps)
* **学术定位**：代表经典的“多采样点逆向可达性地图（Sampled IRM）”流派。
* **复现指南**：
  * 该库基于 PyTorch Kinematics 实现了用于移动操作机器人的可达性地图生成和底座放置（Base Placement）评估。
  * **对接方式**：使用它为你当前的机器人模型（如 Franka）离线生成一个标准的三维/六维可达性网格地图。在线规划时，在相同的 TCP 目标位姿下查询该地图，得到底座候选点，并采用其内置的碰撞检测完成避障过滤。
  * **对比点**：对比它生成的离线网格文件大小（MB）与本项目 CSC 压缩矩阵的大小，以及在线多目标点查询的平均延迟。
