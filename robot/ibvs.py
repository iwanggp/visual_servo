"""基于图像的视觉伺服（IBVS）：点特征。

只做计算，不依赖任何硬件或仿真器。

约定
- 相机坐标系：Z 沿光轴向前，X 向右，Y 向下。
- 特征用归一化图像坐标 (x, y) = (X/Z, Y/Z)，已经除掉了焦距。
- 相机速度 v_c = (vx, vy, vz, wx, wy, wz)，在相机自身坐标系里表示。
"""
import numpy as np


def project(points_cam):
    """相机坐标系里的 N×3 个点 -> N×2 归一化图像坐标。"""
    P = np.asarray(points_cam, dtype=float)
    return P[:, :2] / P[:, 2:3]


def interaction_matrix(xy, Z):
    """点特征的交互矩阵 L（2N×6），满足  ṡ = L · v_c。

    xy: N×2 归一化图像坐标。
    Z: 每个点的深度，即沿光轴方向的距离（相机坐标系里的 Z 分量，不是点到相机的直线距离）。
       可以给 N 个数（形状 (N,) 或 (N,1)），也可以给一个数让所有点共用。
       必须是有限的正数：Z ≤ 0 表示点在相机后面或镜头平面上，公式不再有意义，
       这时抛 ValueError，而不是悄悄算出错的或无穷大的结果。
    """
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"xy 应当是 N×2，实际形状是 {xy.shape}")
    n = len(xy)
    Z = np.asarray(Z, dtype=float)
    if Z.size == 1:
        Z = np.full(n, Z.item())
    elif Z.size == n and Z.shape in ((n,), (n, 1)):
        Z = Z.reshape(n)
    else:
        raise ValueError(f"Z 应当是一个数或 {n} 个数，实际形状是 {Z.shape}")
    if not np.all(np.isfinite(Z)) or np.any(Z <= 0):
        raise ValueError(f"深度 Z 必须是有限的正数，实际是 {Z}")
    rows = []
    for (x, y), z in zip(xy, Z):
        rows.append([-1 / z, 0, x / z, x * y, -(1 + x * x), y])
        rows.append([0, -1 / z, y / z, 1 + y * y, -x * y, -x])
    return np.array(rows)


def control(xy, xy_goal, Z, gain=0.5):
    """控制律  v_c = -λ · L⁺ · e，其中 e = s - s*。

    Z 的要求见 interaction_matrix（必须是有限的正数，否则抛 ValueError）。
    返回 (相机速度 6 维, 误差向量 2N 维)。
    """
    e = (np.asarray(xy, dtype=float) - np.asarray(xy_goal, dtype=float)).ravel()
    L = interaction_matrix(xy, Z)
    return -gain * np.linalg.pinv(L) @ e, e
