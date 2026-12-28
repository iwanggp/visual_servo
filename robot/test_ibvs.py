"""核对交互矩阵：让相机动一小步，特征的实际变化应当等于 L·v·dt。"""
import numpy as np
from ibvs import project, interaction_matrix


def test_interaction_matrix_matches_finite_difference():
    rng = np.random.default_rng(0)
    P = rng.uniform([-0.3, -0.3, 0.5], [0.3, 0.3, 1.5], size=(4, 3))
    L = interaction_matrix(project(P), P[:, 2])
    dt = 1e-6
    for k in range(6):
        v = np.zeros(6)
        v[k] = 1.0
        # 相机以 (v, w) 运动时，静止的点在相机坐标系里的速度是 -v - w×P
        P2 = P + dt * (-v[:3] - np.cross(v[3:], P))
        numeric = (project(P2) - project(P)).ravel() / dt
        assert np.allclose(numeric, L @ v, atol=1e-4), f"第 {k} 个速度分量不一致"


if __name__ == "__main__":
    test_interaction_matrix_matches_finite_difference()
    print("交互矩阵核对通过")
