"""
py2/config.py — 全局配置中心
所有可调参数集中管理，避免散落在各模块中的硬编码。
"""
import os
import numpy as np

# === 项目路径配置 ===
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY2_DIR = os.path.dirname(os.path.abspath(__file__))

# 输出目录
OUTPUT_DIR = os.path.join(PY2_DIR, "output")
PKL_DIR = os.path.join(OUTPUT_DIR, "pkl")
PIC_DIR = os.path.join(OUTPUT_DIR, "pic")

# 离线数据包路径
OFFLINE_CACHE_FILE = os.path.join(PKL_DIR, "half_plane_raw.pkl")
EXPORT_PKL_PATH = os.path.join(PKL_DIR, "idrm_3d.pkl")
EXPORT_NPZ_PATH = os.path.join(PKL_DIR, "idrm_3d.npz")
OFFLINE_MODEL_ID = "franka-panda166-arm-only-v2"

# === 半平面采样参数 ===
RESOLUTION = 0.03           # 网格分辨率 (m)
X_RANGE = [0.0, 0.95]       # 半平面 X 范围 (m)，已根据 1mm 精确扫描结果 [0.0, 0.9321] 优化收紧
Z_RANGE = [-0.5, 1.35]      # 网格锚定于 0，实际下界为 -0.48m；为 -0.42m 可达边界保留余量
Y_PLANE = 0.0              # 采样平面 Y 坐标

NUM_DIRECTIONS = 400        # 斐波那契球均匀方向采样数
IK_TRIALS = 20              # 每个方向的 IK 求解尝试次数
VOXEL_RES = RESOLUTION      # 体素分辨率，与网格分辨率一致

# === 评分权重 (半平面采样评分) ===
SAMPLING_WEIGHTS = {
    "manipulability": 0.4,
    "limit_margin": 0.2,
    "inv_condition": 0.2,
    "reach_density": 0.2,
}

# === 在线 Twist 旋转采样参数 ===
TWIST_STEP = 5              # 手腕自由度释放步长 (度)，越小候选点空间越丰富

# A full 360-degree spatial sweep is required to rotate the offline half-plane
# into all possible mobile-base placements. Gripper task symmetry is a separate
# quotient and must not truncate this spatial recovery sweep.
BASE_SWEEP_PERIOD_DEG = 360
GRIPPER_SYMMETRY_PERIOD_DEG = 180
TWIST_PERIOD_DEG = BASE_SWEEP_PERIOD_DEG  # backwards-compatible alias

# Expand each recovered arm-base candidate into the yaw/q1-equivalent family.
# The expansion uses planner yaw bins and then rechecks the offset platform.
EXPAND_BASE_YAW_FROM_JOINT1 = True
BASE_YAW_EXPANSION_STEP_DEG = 10.0
BASE_YAW_EXPANSION_CHUNK_SIZE = 2048

# === Viterbi 代价函数权重 ===
VITERBI_WEIGHTS = {
    'alpha': 2.0,   # 基座移动距离权重
    'eta': 1.0,     # 关节运动 (时间) 权重
    'beta': 3.0,    # 操作度权重 (奖励项，计算时取负)
    'gamma': 1.0,   # 关节极限裕度权重
    'delta': 1.5,   # 避障梯度权重
}

# === Franka 机械臂关节极限 (Rad) ===
FRANKA_Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
FRANKA_Q_MAX = np.array([ 2.8973,  1.7628,  2.8973, -0.0698,  2.8973,  3.7525,  2.8973])

# Franka URDF 底座高度偏移 (m)
FRANKA_BASE_Z_OFFSET = 0.0

# === Mobile base pose model (Scheme B) ===
# The offline map is interpreted as arm-base-centric. Online planning converts
# each arm-base candidate T_WA into the real mobile-base pose T_WB using:
#     T_WA = T_WB * T_BA
# Fixed-height transform from the wheel-center ground frame B to panda_link0 A.
BASE_TO_ARM_TRANSLATION = np.array([0.188468, 0.0, 0.614934], dtype=float)  # [dx, dy, dz] in B frame (m)
BASE_TO_ARM_RPY_DEG = np.array([0.0, 0.0, 0.0], dtype=float)      # fixed mount orientation B->A

# SolidWorks world AABBs transformed into B. They are conservative online
# collision proxies; offline occupancy contains the Franka arm only.
MOBILE_BASE_COLLISION_BOXES = [
    {
        "name": "chassis",
        "min": [-0.311830, -0.227000, 0.085734],
        "max": [0.302000, 0.227000, 0.295734],
    },
    {
        "name": "power_frame_and_unit",
        "min": [-0.410000, -0.242500, 0.265234],
        "max": [0.000000, 0.242500, 0.675234],
    },
    {
        "name": "control_box",
        "min": [-0.440000, -0.241000, 0.555234],
        "max": [-0.024200, 0.241000, 0.643234],
    },
    {
        "name": "fixed_lift",
        "min": [0.000000, -0.150000, 0.265234],
        "max": [0.300000, 0.150000, 0.575234],
    },
    {
        "name": "wheel_front_left",
        "min": [0.143414, 0.096890, 0.000000],
        "max": [0.317194, 0.199229, 0.174469],
    },
    {
        "name": "wheel_rear_left",
        "min": [0.143414, -0.183110, 0.000000],
        "max": [0.317194, -0.080771, 0.174469],
    },
    {
        "name": "wheel_front_right",
        "min": [-0.280586, 0.096890, 0.000000],
        "max": [-0.106806, 0.199229, 0.174469],
    },
    {
        "name": "wheel_rear_right",
        "min": [-0.253932, -0.242972, 0.002517],
        "max": [-0.154063, -0.073687, 0.171952],
    },
]

YAW_GRID_DEG = 10.0          # Viterbi/merge yaw bin resolution for base pose states
YAW_COST_WEIGHT = 0.25       # Additional transition cost for mobile-base yaw changes

# === 在线查询约束阈值 ===
BASE_Z_TOLERANCE = 0.01     # 底座高度容差 (m)
# Candidate-generation tolerance matched to the angular coverage of 400
# Fibonacci directions. Returned platform poses are still projected to SE(2),
# and selected poses are checked by exact FK/IK in the final verification.
UPRIGHT_TOLERANCE_DEG = 10.0
UPRIGHT_THRESHOLD = np.cos(np.deg2rad(UPRIGHT_TOLERANCE_DEG))

# === ik2 直接 IK 求解参数 ===
# 直接 IK 在世界系地面 (x, y) 网格上扫描底座候选，与 py2 半平面 X_RANGE/Z_RANGE
# （TCP 局部坐标系）语义不同，故单独定义。
# 采样分辨率与 py2 离线 iDRM 对齐：VOXEL_RES=0.03m、TWIST_STEP=5°，
# 即"图6 的网格/yaw 分辨率就按多少采"。注意直接 IK 每点是真算 IK+碰撞，
# 密度对齐后单步点数约 48 万，全 6 步耗时可达小时级，请按需运行。
IK_GRID_RES = 0.05            # 地面网格分辨率 (m)，与 py2 VOXEL_RES 一致
IK_YAW_STEP_DEG = 10           # 底座 yaw(twist) 扫描步长 (度)，与 py2 TWIST_STEP 一致
IK_YAW_PERIOD_DEG = 360       # 底座 yaw 扫描周期 (度)
# 圆采样半径 = range_radius + 挂载水平偏移 + 此余量 (m)
IK_REACH_MARGIN = 0.15

# === Viterbi 内存安全参数 ===
CHUNK_SIZE = 2000           # DP 转移矩阵分块大小
SPARSE_VITERBI_THRESHOLD = 3000
SPARSE_VITERBI_NEIGHBORS = 64
SPARSE_VITERBI_YAW_SCALE_M = 0.30

# === 网格聚类参数 ===
CLUSTER_GRID_RES = 0.05      # 聚类网格分辨率 (m)，与离线采样 RESOLUTION 一致
STAY_BONUS = 0.5             # 同格子奖励: 相邻 step 选同一格子时降低转移代价

# === FK / IK 验证开关 ===
FK_DEBUG = True             # 是否启用 FK 正运动学验证
IK_VERIFY = True            # 是否对共享 base 位置进行 IK 可达性验证
MAX_VERIFICATION_REPLANS = 8

# === 并行计算参数 ===
CPU_USAGE_RATIO = 0.95       # 使用 CPU 核心比例 (防止卡死)
