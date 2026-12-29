"""7 轴机械臂的正运动学、雅可比和数值逆解。只依赖 numpy。

仿真里用它来：把“末端该在哪”换成关节角去摆姿态；把末端速度换成关节速度。
（算法那边 robot/ 如果有自己的雅可比，第二步以 robot/ 的为准，这里只留作仿真侧的核对。）
"""
import numpy as np

from config import DH, N_JOINTS


def _rot_x(deg):
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    m = np.eye(4); m[1:3, 1:3] = [[c, -s], [s, c]]; return m


def _rot_z_rad(rad):
    c, s = np.cos(rad), np.sin(rad)
    m = np.eye(4); m[0:2, 0:2] = [[c, -s], [s, c]]; return m


def _trans(x, y, z):
    m = np.eye(4); m[:3, 3] = [x, y, z]; return m


def joint_origin(i):
    """第 i 行（0 起）不含关节转角的固定部分：父连杆坐标系 -> 关节坐标系。关节绕它的 Z 轴转。"""
    alpha, a, d, theta = DH[i]
    return _rot_x(alpha) @ _trans(a / 1000, 0, d / 1000) @ _rot_z_rad(np.radians(theta))


ORIGINS = [joint_origin(i) for i in range(len(DH))]


def link_poses(q):
    """每节连杆在基座里的位姿（7 个），最后再加末端 E，共 8 个 4×4。"""
    m, out = np.eye(4), []
    for i in range(N_JOINTS):
        m = m @ ORIGINS[i] @ _rot_z_rad(q[i])
        out.append(m.copy())
    out.append(m @ ORIGINS[N_JOINTS])
    return out


def fk(q):
    """T_W_E。"""
    return link_poses(q)[-1]


def jacobian(q):
    """6×7：关节速度 -> 末端原点的线速度和角速度，都在基座坐标系里表示。"""
    poses = link_poses(q)
    p_e = poses[-1][:3, 3]
    J = np.zeros((6, N_JOINTS))
    for i in range(N_JOINTS):
        z, p = poses[i][:3, 2], poses[i][:3, 3]
        J[:3, i] = np.cross(z, p_e - p)
        J[3:, i] = z
    return J


def _rotvec(R):
    s = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    sin_a, cos_a = np.linalg.norm(s), 0.5 * (np.trace(R) - 1)
    angle = np.arctan2(sin_a, cos_a)
    if sin_a > 1e-9:
        return angle * s / sin_a
    if cos_a > 0:
        return s
    axis = np.sqrt(np.clip((np.diag(R) + 1) / 2, 0, None))      # 转角接近 180 度
    return angle * axis


def pose_error(T_now, T_goal):
    """6 维：位置差和姿态差（旋转向量），都在基座坐标系里。"""
    return np.concatenate([T_goal[:3, 3] - T_now[:3, 3], _rotvec(T_goal[:3, :3] @ T_now[:3, :3].T)])


def ik(T_goal, q_seed, iters=200, damping=1e-3, tol=1e-9):
    """阻尼最小二乘逆解，从 q_seed 出发找最近的解。返回 (q, 剩余位置误差 米, 剩余姿态误差 弧度)。"""
    q = np.array(q_seed, dtype=float)
    for _ in range(iters):
        e = pose_error(fk(q), T_goal)
        if np.linalg.norm(e) < tol:
            break
        J = jacobian(q)
        q = q + J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
    e = pose_error(fk(q), T_goal)
    return q, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))


def manipulability(q):
    return float(np.sqrt(max(np.linalg.det(jacobian(q) @ jacobian(q).T), 0.0)))


# 示教姿态的种子：逆解都从它出发，所以整个工作范围用的是同一种手臂构型。
# 由随机起点的逆解里挑的：在整个工作范围（偏差 ±3 厘米、相机高度 0.11 ~ 0.30 米）离关节限位最远的一个。
Q_SEED = np.radians([-7.3, -13.0, 8.2, -116.1, 89.0, 1.6, -38.9])
