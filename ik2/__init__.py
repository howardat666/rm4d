"""
ik2/ — 直接 IK 求解的 TCP→移动底座规划

与 py2/ 的区别：去掉离线 iDRM 采样包，改为对每个 TCP 直接在线 IK 求解。
底座候选由 (x, y) 地面网格 × 底座 yaw(twist) 离散扫描生成，每个候选姿态下
直接对 TCP 做 IK，再依次过滤：关节限位 / FK 位置姿态误差 / 机械臂自碰撞 /
机械臂-障碍物碰撞 / 底盘-障碍物碰撞(yaw 感知) / 底座高度与直立约束。

候选数据结构与 py2/run_online.py 的 step_data_raw 完全同构，从而可以复用
py2 的 global_grid_merge + ViterbiPlanner + 全套可视化。
"""
