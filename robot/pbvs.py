"""基于位姿的视觉伺服（PBVS）。

只做计算，不依赖任何硬件或仿真器。

约定（与 ibvs.py 一致）
- 相机坐标系：Z 沿光轴向前，X 向右，Y 向下。
- 相机速度 v_c = (vx, vy, vz, wx, wy, wz)，在相机自身坐标系里表示。
- 位姿写成 (R, t)：R 是 3×3 旋转矩阵，t 是 3 维位置。
  “A 在 B 里的位姿 (R, t)”指：A 坐标系里的点 p 换到 B 坐标系是 R·p + t。
- 相对位姿 (R_rel, t_rel)：**当前相机在目标相机坐标系里的位姿**。到位时 R_rel = I，t_rel = 0。
- 姿态误差用旋转向量 θu：方向是转轴，长度是转角（弧度，0 ~ π）。

两种控制律（Chaumette & Hutchinson 2006, Part I 的 PBVS 一节）
- control()：误差取 (t_rel, θu)。相机在空间里走直线，但目标可能滑出画面。
- control_target()：误差取 (目标在相机里的位置 - 它该在的位置, θu)。
  目标原点在画面里走直线、不会出视野，但相机在空间里的路线是弯的。
"""
import numpy as np


def skew(a):
    """叉乘矩阵 [a]×，满足 [a]× · b = a × b。"""
    return np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]], dtype=float)


def rotvec_to_matrix(w):
    """旋转向量 θu -> 旋转矩阵（罗德里格斯公式）。"""
    w = np.asarray(w, dtype=float)
    angle = np.linalg.norm(w)
    if angle < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / angle)
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def matrix_to_rotvec(R):
    """旋转矩阵 -> 旋转向量 θu，转角在 [0, π]。

    转角正好是 π 时转轴的正负号定不下来（u 和 -u 是同一个旋转），这里任取一个。
    """
    R = np.asarray(R, dtype=float)
    # R - Rᵀ 里藏着 sinθ·u，对角线里藏着 cosθ
    s = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    sin_a = np.linalg.norm(s)
    cos_a = 0.5 * (np.trace(R) - 1)
    angle = np.arctan2(sin_a, cos_a)
    if sin_a > 1e-6:
        return angle * s / sin_a
    if cos_a > 0:
        return s  # 转角接近 0，θu ≈ sinθ·u
    # 转角接近 π：sinθ 太小，转轴改从对称部分 (R + Rᵀ)/2 = cosθ·I + (1-cosθ)·u·uᵀ 里取
    M = 0.5 * (R + R.T) - cos_a * np.eye(3)
    u = M[:, np.argmax(np.diag(M))]
    u = u / np.linalg.norm(u)
    if u @ s < 0:
        u = -u
    return angle * u


def relative_pose(R_cur, t_cur, R_goal, t_goal):
    """两个相机位姿（在同一个参考系里，比如世界） -> 当前相机在目标相机坐标系里的位姿。"""
    R_cur, R_goal = np.asarray(R_cur, dtype=float), np.asarray(R_goal, dtype=float)
    d = np.asarray(t_cur, dtype=float) - np.asarray(t_goal, dtype=float)
    return R_goal.T @ R_cur, R_goal.T @ d


def relative_pose_from_target(R_co, t_co, R_co_goal, t_co_goal):
    """用“看到的目标位姿”算相对位姿，不需要知道相机在世界里的位置。

    (R_co, t_co)：现在目标（比如一个码）在相机坐标系里的位姿，由位姿估计给出。
    (R_co_goal, t_co_goal)：相机到位时，目标应当在相机坐标系里的位姿。
    """
    R_co, R_co_goal = np.asarray(R_co, dtype=float), np.asarray(R_co_goal, dtype=float)
    R_rel = R_co_goal @ R_co.T
    return R_rel, np.asarray(t_co_goal, dtype=float) - R_rel @ np.asarray(t_co, dtype=float)


def control(R_rel, t_rel, gain=0.5):
    """控制律（相机走直线）：v = -λ · R_relᵀ · t_rel，ω = -λ · θu。

    输入是当前相机在目标相机坐标系里的位姿。
    返回 (相机速度 6 维, 误差向量 6 维 = (t_rel, θu))。
    平移和转动互不影响，两部分误差都按 ė = -λe 指数衰减。
    """
    R_rel = np.asarray(R_rel, dtype=float)
    t_rel = np.asarray(t_rel, dtype=float)
    theta_u = matrix_to_rotvec(R_rel)
    # t_rel 是在目标相机系里量的，乘 R_relᵀ 换到当前相机系；θu 在两个系里是同一个向量
    v = -gain * R_rel.T @ t_rel
    w = -gain * theta_u
    return np.concatenate([v, w]), np.concatenate([t_rel, theta_u])


def control_target(R_co, t_co, R_co_goal, t_co_goal, gain=0.5):
    """控制律（目标原点在画面里走直线）：v = -λ · ((t* - t) + t × θu)，ω = -λ · θu。

    t = t_co 是目标在相机里的位置，t* = t_co_goal 是它该在的位置。
    返回 (相机速度 6 维, 误差向量 6 维 = (t - t*, θu))。
    比 control() 多出来的 t × θu 一项，是为了抵消相机转动带来的目标位置变化。
    """
    t_co = np.asarray(t_co, dtype=float)
    R_rel, _ = relative_pose_from_target(R_co, t_co, R_co_goal, t_co_goal)
    theta_u = matrix_to_rotvec(R_rel)
    e_t = t_co - np.asarray(t_co_goal, dtype=float)
    v = -gain * (-e_t + np.cross(t_co, theta_u))
    w = -gain * theta_u
    return np.concatenate([v, w]), np.concatenate([e_t, theta_u])
