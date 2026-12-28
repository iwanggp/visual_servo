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

    xy: N×2 归一化图像坐标；Z: 每个点的深度（N 个数，或一个数给所有点用）。
    """
    xy = np.asarray(xy, dtype=float)
    Z = np.broadcast_to(np.asarray(Z, dtype=float), (len(xy),))
    rows = []
    for (x, y), z in zip(xy, Z):
        rows.append([-1 / z, 0, x / z, x * y, -(1 + x * x), y])
        rows.append([0, -1 / z, y / z, 1 + y * y, -x * y, -x])
    return np.array(rows)


def control(xy, xy_goal, Z, gain=0.5):
    """控制律  v_c = -λ · L⁺ · e，其中 e = s - s*。

    返回 (相机速度 6 维, 误差向量 2N 维)。
    """
    e = (np.asarray(xy, dtype=float) - np.asarray(xy_goal, dtype=float)).ravel()
    L = interaction_matrix(xy, Z)
    return -gain * np.linalg.pinv(L) @ e, e
