# ik2 — 直接 IK 求解的 TCP→移动底座规划

与 `py2/` 的区别：去掉离线 iDRM 采样包，改为对每个 TCP **直接在线 IK 求解**。
底座候选由 (x, y) 地面网格 × 底座 yaw(twist) 离散扫描生成，每个候选姿态下
直接对 TCP 做 IK，再依次过滤：关节限位 / FK 位置姿态误差 / 机械臂自碰撞 /
机械臂-障碍物碰撞 / 底盘-障碍物碰撞(yaw 感知 AABB) / 底座高度与直立约束。

候选数据结构与 `py2/run_online.py` 的 `step_data_raw` 完全同构，因此复用 py2 的
`global_grid_merge` → `ViterbiPlanner` → 全套可视化（`plot_*`，5 张图）。

## 运行

```bash
python3 ik2/run_direct_ik.py
```

## 并行

`ik2/direct_ik.py` 使用手工 `fork` + `Pipe` 进程池（沙箱无 `/dev/shm`，故不用
`multiprocessing.Pool`）。每个 worker 子进程持有独立 `BulletClient(DIRECT)` + `Franka`，
与 py2 离线 sampler 的多进程模式一致，可真正并行 PyBullet 计算。worker 数默认取
CPU 数（可用环境变量 `IK_WORKERS` 覆盖）。

## 采样密度（与 py2 iDRM 对齐）

见 `py2/config.py` 中 `ik2` 参数段：

- `IK_GRID_RES = 0.03`   — 地面网格分辨率，与 py2 `VOXEL_RES` 一致
- `IK_YAW_STEP_DEG = 5`  — 底座 yaw 扫描步长，与 py2 `TWIST_STEP` 一致
- 圆采样半径 = `Franka.range_radius + 挂载水平偏移 + IK_REACH_MARGIN`

## 产物

`ik2/output/pic/` 下 5 张图（与 py2 命名一致）：

- `1_viterbi_result.png`      路径结果
- `2_global_grid_map.png`     全局网格地图
- `3_grid_score_maps.png`     网格评分地图
- `4_viterbi_cost_maps.png`   代价地图
- `6_yaw_sector_score_maps.png` yaw 扇区评分地图

## 实测耗时（4 核，密度 0.03/5°，含 3 个障碍）

- 单 TCP 约 24 分钟（扫描 ~48.5 万底座姿态）
- 6 个 TCP 全量约 2.4 小时
