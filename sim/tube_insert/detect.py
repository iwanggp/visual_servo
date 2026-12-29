"""从一张手腕相机的图里找码、估计码在相机里的位姿。

只用图像和设计值（内参、码的边长和编号），不碰仿真真值：这个文件不导入任何 Isaac 的东西，
也不读 truth.json。第二步闭环时控制器拿到的就是这里的输出。

坐标约定见 config.py：相机系 X 右 Y 下 Z 前；码系原点在码中心，X 右 Y 上 Z 垂直码面向外。
"""
from dataclasses import dataclass

import cv2
import numpy as np

import config as c

_h = c.TAG_SIZE / 2
# 码四个角在码系里的位置，顺序和 cv2.aruco 给的一样：左上、右上、右下、左下
TAG_CORNERS = np.array([[-_h, _h, 0], [_h, _h, 0], [_h, -_h, 0], [-_h, -_h, 0]], dtype=np.float64)


@dataclass
class Detection:
    found: bool                 # 这一帧有没有看到指定编号的码
    R: np.ndarray = None        # 码在相机里的姿态（3×3）
    t: np.ndarray = None        # 码在相机里的位置（米）
    corners: np.ndarray = None  # 4×2 像素坐标
    reproj_px: float = np.nan   # 重投影误差（均方根，像素）
    ambiguity: float = np.nan   # 平面位姿两个解的重投影误差之比（另一个解 ÷ 选中的解），越大越不容易选错
    T: np.ndarray = None        # 同一个位姿的 4×4 写法 T_C_T

    def Rt(self):
        """robot/tube_insert.py 的 tag_in_cam：看到了给 (R, t)，没看到给 None。"""
        return (self.R, self.t) if self.found else None


def _make_detector():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 50
    params.cornerRefinementMinAccuracy = 0.01
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, c.TAG_FAMILY)), params)


_DETECTOR = _make_detector()


def _project(R, t, K):
    p = TAG_CORNERS @ R.T + t
    return p[:, :2] / p[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]


def _rz(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def _refine_on_plane(px, R0, t0, normal, K):
    """已知码面法线在相机里的方向时，只解“绕法线的转角 + 位置”4 个量（高斯-牛顿法，数值求导）。"""
    z = normal / np.linalg.norm(normal)
    x = R0[:, 0] - (R0[:, 0] @ z) * z                 # 自由解的 X 轴投到码面上，当作转角的起点
    x /= np.linalg.norm(x)
    base = np.column_stack([x, np.cross(z, x), z])

    def residual(p):
        return (_project(base @ _rz(p[0]), p[1:], K) - px).ravel()

    p = np.concatenate([[0.0], t0])
    for _ in range(15):
        r = residual(p)
        J = np.column_stack([(residual(p + d) - r) / 1e-6 for d in np.eye(4) * 1e-6])
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        p = p + step
        if np.linalg.norm(step) < 1e-10:
            break
    return base @ _rz(p[0]), p[1:], float(np.sqrt(np.mean(residual(p) ** 2)))


def detect_tag(image, K=c.K, dist=c.DIST, tag_id=c.TAG_ID, tag_normal_in_cam=None, corner_noise=None):
    """image：灰度或 BGR 图。返回 Detection。

    tag_normal_in_cam 不给：普通的 6 自由度解（“自由解”），码面朝哪完全由这一帧图像定。
    tag_normal_in_cam 给了（码面法线 Z_T 在相机系里的方向）：码面朝向直接用它，图像只定位置和绕法线的转角（“平面解”）。
        这个方向可以由关节角和示教得到：架子平放在桌上，Z_T 就是基座的 Z，换到相机里是 R_W_C(q)ᵀ·(0,0,1)，见 plane_normal_in_cam()。
        它不是仿真真值；真机上它的误差来自桌面不平、手眼标定和运动学误差。
    corner_noise：(标准差 像素, 随机数发生器)。给了就在检测到的四个角点上再加高斯噪声（只用于“加噪声看什么时候失败”的试验）。
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = _DETECTOR.detectMarkers(gray)
    if ids is None:
        return Detection(False)
    hits = [k for k, i in enumerate(ids.ravel()) if i == tag_id]
    if len(hits) != 1:
        return Detection(False)
    px = corners[hits[0]].reshape(4, 2).astype(np.float64)
    if corner_noise is not None:
        px = px + corner_noise[1].normal(0.0, corner_noise[0], px.shape)
    # 平面方形有两个解（码面朝两个方向倾斜），IPPE 两个都给，按重投影误差从小到大排
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(TAG_CORNERS, px, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if n < 1:
        return Detection(False)
    errs = np.asarray(errs).ravel()
    R, _ = cv2.Rodrigues(rvecs[0])
    t = np.asarray(tvecs[0]).ravel()
    reproj, ambiguity = float(errs[0]), float(errs[1] / max(errs[0], 1e-9)) if n > 1 else np.inf
    if tag_normal_in_cam is not None:
        R, t, reproj = _refine_on_plane(px, R, t, np.asarray(tag_normal_in_cam, dtype=float), K)
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return Detection(True, R, t, px, reproj, ambiguity, T)


def plane_normal_in_cam(q):
    """架子平放在桌面上时，码面法线在相机系里的方向：由关节角（正运动学）和手眼关系算，不用图像也不用真值。"""
    import kin
    return (kin.fk(q) @ c.T_E_C)[:3, :3].T @ np.array([0.0, 0.0, 1.0])


def hole_in_cam(det, row=c.TARGET_HOLE[0], col=c.TARGET_HOLE[1]):
    """由检测结果和图纸推算孔在相机里的位姿 T_C_H（4×4）。没看到码返回 None。"""
    return det.T @ c.hole_in_tag(row, col) if det.found else None


def tip_error(T_C_H):
    """管尖相对孔的三个量（和 robot/tube_insert.py 的定义一样）：
    lateral 管尖到孔轴的距离，depth 管尖沿孔轴的位置（进孔为正），tilt 管轴和孔轴的夹角（弧度）。"""
    T_H_P = np.linalg.inv(T_C_H) @ c.T_C_P
    p = T_H_P[:3, 3]
    return float(np.hypot(p[0], p[1])), float(p[2]), float(np.arccos(np.clip(T_H_P[2, 2], -1, 1))), p[:2].copy()
