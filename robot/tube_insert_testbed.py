"""插试管测试用的“假世界”：一台 7 轴机械臂的运动学、架子、码的位姿测量（可加噪声）、孔壁余量。

只给 robot/test_tube_insert.py 和 robot/test_joint_map.py 用，不是算法的一部分。
没有物理：试管和架子不会真的碰撞，“卡住”是人为让关节不再前进来模拟的。

尺寸（协调人转来的仿真场景尺寸，仿真那边还没提交，这里只当测试输入用）
- 试管外径 13 毫米，底部是半径 6.5 毫米的半球；孔径 15 毫米（径向间隙 1 毫米）。
- 架子高 70 毫米，顶板厚 3 毫米（深度 0 ~ 3 毫米），底板厚 5 毫米、不打孔，
  所以管尖从孔口往下 65 毫米顶到底板。中间还有一层打孔的隔板，离桌面 30 ~ 33 毫米，
  也就是在孔口下方 37 ~ 40 毫米（70 - 33 = 37，70 - 30 = 40）。
- 相机光轴和试管平行，偏开管轴 65 毫米，比管尖高 170 毫米；640×480，焦距 500 像素。
- 码边长 36 毫米，平贴架子顶面，目标孔在码的 +X 方向 65 毫米。
机械臂是自己随手定的 7 轴（不是仿真里那台），只为了有一个真实形状的 6×7 雅可比。
"""
import numpy as np

from pbvs import rotvec_to_matrix, matrix_to_rotvec
from joint_map import jacobian_to_camera_frame

DT = 0.02

# ---------- 机械臂 ----------
# 第 i 个关节：先平移 OFFSETS[i]，再绕 AXES[i] 转 q[i]。最后再平移 FLANGE 到法兰。
AXES = np.array([[0, 0, 1], [0, 1, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1]], dtype=float)
OFFSETS = np.array([[0, 0, 0.33], [0, 0, 0], [0, 0, 0.32], [0.08, 0, 0], [-0.08, 0, 0.38], [0, 0, 0],
                    [0.09, 0, 0]], dtype=float)
FLANGE = np.array([0, 0, 0.10])
N = 7
Q_MIN = np.full(N, -2 * np.pi)   # 和仿真那边一样是占位值，不是真机限位
Q_MAX = np.full(N, 2 * np.pi)
QD_MAX = 1.0

# 法兰系 E 里：管尖在 +Z 0.15 米处、管轴沿 +Z；相机偏开 65 毫米、比管尖高 170 毫米、光轴沿 +Z
TIP_IN_E = np.array([0, 0, 0.15])
CAM_IN_E = np.array([0.065, 0, -0.02])
TUBE_IN_CAM = (np.eye(3), TIP_IN_E - CAM_IN_E)

TUBE_RADIUS = 0.0065
HOLE_RADIUS = 0.0075
PLATES = ((0.0, 0.003), (0.037, 0.040))   # 顶板、隔板各自的深度范围
BOTTOM_DEPTH = 0.065

FOCAL_PX, HALF_W, HALF_H = 500.0, 320.0, 240.0
TAG_SIZE = 0.036
TAG_CORNERS = 0.5 * TAG_SIZE * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
HOLE_IN_TAG = (np.eye(3), np.array([0.065, 0, 0]))

# 示教时：码在世界里的位置（架子顶面，高 68 毫米），码系 Z 朝下（指向架子里），X 和世界 X 同向
TAG_TAUGHT = np.array([0.42, 0.05, 0.068])
R_TAG_TAUGHT = rotvec_to_matrix([np.pi, 0, 0])
START_HEIGHT = 0.04   # 示教位置：管尖在示教孔口正上方 4 厘米，管竖直


def flange_pose(q):
    R, t = np.eye(3), np.zeros(3)
    for i in range(N):
        t = t + R @ OFFSETS[i]
        R = R @ rotvec_to_matrix(AXES[i] * q[i])
    return R, t + R @ FLANGE


def camera_pose(q):
    R, t = flange_pose(q)
    return R, t + R @ CAM_IN_E


def camera_jacobian(q):
    """6×7 相机雅可比（相机原点、相机系、线速度在前），先算世界系的法兰雅可比再换。"""
    R, t = np.eye(3), np.zeros(3)
    axes, origins = [], []
    for i in range(N):
        t = t + R @ OFFSETS[i]
        axes.append(R @ AXES[i])
        origins.append(t.copy())
        R = R @ rotvec_to_matrix(AXES[i] * q[i])
    p_flange = t + R @ FLANGE
    J = np.zeros((6, N))
    for i in range(N):
        J[:3, i] = np.cross(axes[i], p_flange - origins[i])
        J[3:, i] = axes[i]
    return jacobian_to_camera_frame(J, R, R @ CAM_IN_E)


def solve_ik(R_goal, t_goal, q0, iters=200):
    """让相机到达 (R_goal, t_goal) 的关节角，牛顿迭代。只用来摆起点。"""
    q = np.array(q0, dtype=float)
    for _ in range(iters):
        R, t = camera_pose(q)
        err = np.concatenate([R.T @ (t_goal - t), matrix_to_rotvec(R.T @ R_goal)])
        if np.linalg.norm(err) < 1e-12:
            break
        q = q + np.linalg.pinv(camera_jacobian(q)) @ err
    assert np.linalg.norm(err) < 1e-9, "起点的逆解没有收敛"
    return q


def taught_q():
    """示教位置的关节角：管尖在示教孔口正上方 START_HEIGHT，管竖直朝下，相机在码的正上方。"""
    R_e = rotvec_to_matrix([0, np.pi, 0])            # 法兰 Z 朝下、X 朝世界 -X
    hole = TAG_TAUGHT + R_TAG_TAUGHT @ HOLE_IN_TAG[1]
    t_e = hole + np.array([0, 0, START_HEIGHT]) - R_e @ TIP_IN_E
    return solve_ik(R_e, t_e + R_e @ CAM_IN_E, [0.1, 0.5, 0.0, 1.2, 0.0, 1.4, 0.0])


# ---------- 架子 ----------
class Rack:
    """架子相对示教位置的偏差：水平平移 (dx, dy)、绕竖直轴转 yaw、再倾斜 (tilt_x, tilt_y)，都绕码的中心。"""

    def __init__(self, dx=0.0, dy=0.0, yaw=0.0, tilt_x=0.0, tilt_y=0.0):
        self.R = (rotvec_to_matrix([tilt_x, tilt_y, 0]) @ rotvec_to_matrix([0, 0, yaw]) @ R_TAG_TAUGHT)
        self.t = TAG_TAUGHT + np.array([dx, dy, 0])

    def shifted(self, d):
        """架子被推了 d（世界系，米）之后的新架子。"""
        r = Rack()
        r.R, r.t = self.R, self.t + np.asarray(d, dtype=float)
        return r

    def tag_in_cam(self, q):
        R_wc, t_wc = camera_pose(q)
        return R_wc.T @ self.R, R_wc.T @ (self.t - t_wc)

    def hole_in_cam(self, q):
        R, t = self.tag_in_cam(q)
        return R @ HOLE_IN_TAG[0], R @ HOLE_IN_TAG[1] + t


def world_errors(rack, q):
    """真值：直接在世界系里由正运动学和架子位姿算 (横向偏差, 深度, 倾角, 孔口处横向偏差)。

    故意不调用 tube_insert.py 里的任何函数，也不经过相机系，免得“自己验自己”。
    """
    R_e, t_e = flange_pose(q)
    tip, axis_tube = t_e + R_e @ TIP_IN_E, R_e[:, 2]
    R_h = rack.R @ HOLE_IN_TAG[0]
    centre = rack.t + rack.R @ HOLE_IN_TAG[1]
    x, y, z = R_h.T @ (tip - centre)                 # 管尖在孔系里的坐标：z 就是深度
    ax, ay, az = R_h.T @ axis_tube                   # 管轴方向在孔系里
    tilt = np.arctan2(np.hypot(ax, ay), az)
    mouth = np.hypot(x, y)
    if z > 0 and az > 0.1:                           # 管轴退回到孔口平面（z = 0）的那一点
        mouth = np.hypot(x - z / az * ax, y - z / az * ay)
    return float(np.hypot(x, y)), float(z), float(tilt), float(mouth)


def independent_errors(hole_in_cam, tube_in_cam):
    """同上，但输入是相机系里的孔和管的位姿（给不经过机械臂的测试用）。也不调用 tube_insert.py。"""
    (R_ch, t_ch), (R_ct, t_ct) = hole_in_cam, tube_in_cam
    x, y, z = R_ch.T @ (np.asarray(t_ct, dtype=float) - t_ch)
    ax, ay, az = R_ch.T @ R_ct[:, 2]
    mouth = np.hypot(x, y)
    if z > 0 and az > 0.1:
        mouth = np.hypot(x - z / az * ax, y - z / az * ay)
    return float(np.hypot(x, y)), float(z), float(np.arctan2(np.hypot(ax, ay), az)), float(mouth)


def compose_hole(tag_in_cam):
    R, t = tag_in_cam
    return R @ HOLE_IN_TAG[0], R @ HOLE_IN_TAG[1] + t


# ---------- 码的测量 ----------
def tag_corners_px(tag_in_cam):
    """码的 4 个角在画面里的像素坐标（相对画面中心）；有角在相机后面时返回 None。"""
    R, t = tag_in_cam
    P = (R @ np.c_[TAG_CORNERS, np.zeros(4)].T).T + t
    if np.any(P[:, 2] <= 0.01):
        return None
    return FOCAL_PX * P[:, :2] / P[:, 2:3]


def tag_in_view(tag_in_cam):
    px = tag_corners_px(tag_in_cam)
    return px is not None and bool(np.all(np.abs(px[:, 0]) < HALF_W) and np.all(np.abs(px[:, 1]) < HALF_H))


def planar_pose(xy):
    """4 个角的归一化画面坐标 -> 码的位姿 (R, t)。单应矩阵分解，没有做迭代优化。"""
    A = []
    for (X, Y), (x, y) in zip(TAG_CORNERS, xy):
        A.append([X, Y, 1, 0, 0, 0, -x * X, -x * Y, -x])
        A.append([0, 0, 0, X, Y, 1, -y * X, -y * Y, -y])
    H = np.linalg.svd(np.array(A))[2][-1].reshape(3, 3)
    H = H / (0.5 * (np.linalg.norm(H[:, 0]) + np.linalg.norm(H[:, 1])))
    if H[2, 2] < 0:
        H = -H
    U, _, Vt = np.linalg.svd(np.c_[H[:, 0], H[:, 1], np.cross(H[:, 0], H[:, 1])])
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    return R, H[:, 2]


def measure_pixel(tag_true, noise_px, rng):
    """模拟位姿估计：4 个角加像素噪声（标准差 noise_px），再由单应分解算位姿。"""
    px = tag_corners_px(tag_true) + rng.normal(scale=noise_px, size=(4, 2))
    return planar_pose(px / FOCAL_PX)


def measure_direct(tag_true, rng, pos=0.0, tilt=0.0, yaw=0.0):
    """直接给位姿加噪声：位置每个分量标准差 pos（米）；姿态绕码面内两根轴各 tilt、绕码的法线 yaw（弧度）。"""
    R, t = tag_true
    w = np.array([rng.normal(scale=tilt), rng.normal(scale=tilt), rng.normal(scale=yaw)]) if tilt or yaw \
        else np.zeros(3)
    return R @ rotvec_to_matrix(w), t + (rng.normal(scale=pos, size=3) if pos else 0.0)


# ---------- 孔壁余量 ----------
def wall_margin(hole_in_cam, tube_in_cam):
    """管壁离孔壁最近还剩多少（米），在顶板和隔板的上下沿四个深度处算，取最小。负数表示已经嵌进去了。

    返回 (顶板处的余量, 隔板处的余量)；管还没到那块板时是 inf。
    圆柱段的截面按“管轴穿过这个深度的点 + 半径/cos(倾角)”算（偏保守），半球段按球的截面算。
    """
    (R_ch, t_ch), (R_ct, t_ct) = hole_in_cam, tube_in_cam
    a_h, a_t = R_ch[:, 2], R_ct[:, 2]
    e = t_ct - t_ch
    depth_tip, cos_t = e @ a_h, a_t @ a_h
    centre = e - TUBE_RADIUS * a_t                    # 半球的球心
    out = []
    for plate in PLATES:
        m = np.inf
        for z in plate:
            s = (depth_tip - z) / cos_t               # 管轴上到这个深度的那一点离管尖多远
            if s >= TUBE_RADIUS:                      # 圆柱段
                pt = e - s * a_t
                reach = np.linalg.norm(pt - (pt @ a_h) * a_h) + TUBE_RADIUS / cos_t
            else:                                     # 半球段
                h = abs(centre @ a_h - z)
                if h >= TUBE_RADIUS:
                    continue
                reach = np.linalg.norm(centre - (centre @ a_h) * a_h) + np.sqrt(TUBE_RADIUS ** 2 - h ** 2)
            m = min(m, HOLE_RADIUS - reach)
        out.append(m)
    return tuple(out)


# ---------- 闭环 ----------
def run(ctrl, rack, *, q0=None, steps=3000, measure=None, visible=None, rack_at=None, block_depth=None,
        force=None, lag=None, q_min=Q_MIN, q_max=Q_MAX, qd_max=QD_MAX, dt=DT, hold_last=False):
    """闭环跑到结束（done / failed）或步数用完。

    measure(tag_true, k) -> 位姿：测量模型，不给就用真值。
    visible(k, log) -> bool：这一帧能不能看到码，不给就按码的 4 个角是否都在画面里。
    rack_at(k, log) -> Rack：这一帧架子在哪，不给就不动。
    block_depth：真实深度到这个值以后机械臂被卡住（关节往下插的方向不再前进），模拟顶在孔沿上。
    force(k, log, blocked, hole_axis) -> 3 维力（相机系，牛）：给控制器的接触力；None 表示没有力信号。
    lag：机械臂跟踪速度指令的一阶滞后时间常数（秒）；None 表示指令立刻生效。
    返回 log（dict，每帧一项的列表）和最后一帧的输出。
    """
    q = taught_q() if q0 is None else np.array(q0, dtype=float)
    qd_act = np.zeros(N)
    log = {k: [] for k in ("phase", "lateral", "depth", "tilt", "est_lateral", "est_depth", "est_tilt",
                           "margin_top", "margin_mid", "seen", "descending", "qd", "q", "scale", "sigma",
                           "damping", "hold", "blocked", "in_view")}
    out = None
    blocked = False
    for k in range(steps):
        cur = rack if rack_at is None else rack_at(k, log)
        tag_true = cur.tag_in_cam(q)
        hole_true = compose_hole(tag_true)
        lat, depth, tilt, _ = world_errors(cur, q)
        in_view = tag_in_view(tag_true)
        seen = in_view if visible is None else visible(k, log)
        meas = None
        if seen:
            meas = tag_true if measure is None else measure(tag_true, k)
        f = None if force is None else force(k, log, blocked, hole_true[0][:, 2])
        out = ctrl.step(meas, HOLE_IN_TAG, TUBE_IN_CAM, camera_jacobian(q), q, q_min, q_max, qd_max, dt,
                        contact_force=f)
        m_top, m_mid = wall_margin(hole_true, TUBE_IN_CAM)
        for key, val in (("phase", out.phase), ("lateral", lat), ("depth", depth), ("tilt", tilt),
                         ("est_lateral", out.lateral), ("est_depth", out.depth), ("est_tilt", out.tilt),
                         ("margin_top", m_top), ("margin_mid", m_mid), ("seen", seen),
                         ("descending", out.descending), ("qd", out.qd.copy()), ("q", q.copy()),
                         ("scale", out.joint.scale), ("sigma", out.joint.sigma_min),
                         ("damping", out.joint.damping), ("hold", out.hold_count), ("blocked", blocked),
                         ("in_view", in_view)):
            log[key].append(val)
        if out.status != "running" and not hold_last:
            break
        # 机械臂走一步
        if lag is None:
            qd_act = out.qd
        else:
            qd_act = qd_act + (out.qd - qd_act) * (1 - np.exp(-dt / lag))
        q_new = q + qd_act * dt
        blocked = False
        if block_depth is not None:
            d_new = world_errors(cur, q_new)[1]
            if d_new > block_depth and d_new > depth:      # 再往下就顶住了：这一步不动
                q_new, blocked = q, True
                qd_act = np.zeros(N)
        q = q_new
    return log, out


def true_errors(rack, q):
    return world_errors(rack, q)

