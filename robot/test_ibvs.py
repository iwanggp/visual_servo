"""核对 robot/ibvs.py。

- 交互矩阵：让相机动一小步，特征的实际变化应当等于 L·v·dt。
- 控制律：按 control() 给的速度走一小步，误差应当按 λ·dt 的比例变小（核对误差和增益的符号）。
- 深度 Z 的检查：Z ≤ 0 或形状不对时应当报错。

不需要 pytest，在任何目录下直接运行：
    python robot/test_ibvs.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ibvs import project, interaction_matrix, control  # noqa: E402


def move_camera(P, v, dt):
    """相机以速度 v=(线速度, 角速度) 走 dt 秒后，静止的点在新相机坐标系里的位置（一阶近似）。

    相机以 (v, w) 运动时，静止的点在相机坐标系里的速度是 -v - w×P。
    """
    return P + dt * (-v[:3] - np.cross(v[3:], P))


def random_points(rng, n):
    return rng.uniform([-0.3, -0.3, 0.5], [0.3, 0.3, 1.5], size=(n, 3))


def test_interaction_matrix_matches_finite_difference():
    rng = np.random.default_rng(0)
    P = random_points(rng, 4)
    L = interaction_matrix(project(P), P[:, 2])
    dt = 1e-6
    for k in range(6):
        v = np.zeros(6)
        v[k] = 1.0
        numeric = (project(move_camera(P, v, dt)) - project(P)).ravel() / dt
        assert np.allclose(numeric, L @ v, atol=1e-4), f"第 {k} 个速度分量不一致"


def test_control_error_definition_and_zero_at_goal():
    rng = np.random.default_rng(1)
    P = random_points(rng, 4)
    xy = project(P)
    goal = xy + rng.uniform(-0.05, 0.05, size=xy.shape)
    v, e = control(xy, goal, P[:, 2], gain=0.5)
    assert v.shape == (6,) and e.shape == (8,)
    assert np.allclose(e, (xy - goal).ravel()), "误差应当是 s - s*（现在减目标）"
    v0, e0 = control(xy, xy, P[:, 2], gain=0.5)
    assert np.allclose(v0, 0) and np.allclose(e0, 0), "已经在目标处时速度应当为 0"


def test_control_step_shrinks_error_by_gain_dt_with_3_points():
    """3 个点时 L 是 6×6 可逆，ė = -λe 严格成立：走一小步后误差范数应当变成 (1 - λ·dt) 倍。"""
    rng = np.random.default_rng(2)
    gain, dt = 0.5, 1e-4
    for _ in range(20):
        P = random_points(rng, 3)
        xy = project(P)
        goal = xy + rng.uniform(-0.05, 0.05, size=xy.shape)
        if np.linalg.cond(interaction_matrix(xy, P[:, 2])) > 1e4:
            continue  # 跳过接近奇异的构型
        v, e = control(xy, goal, P[:, 2], gain)
        e_new = (project(move_camera(P, v, dt)) - goal).ravel()
        drop = 1 - np.linalg.norm(e_new) / np.linalg.norm(e)
        assert np.isclose(drop, gain * dt, rtol=0.02), f"误差下降比例 {drop:.3e}，应当约为 {gain * dt:.3e}"


def test_control_step_with_4_points_follows_projected_error():
    """4 个点时 L 是 8×6，走一小步后误差的变化应当是 -λ·dt·L·L⁺·e，范数不会变大。"""
    rng = np.random.default_rng(3)
    gain, dt = 0.5, 1e-4
    for _ in range(20):
        P = random_points(rng, 4)
        xy = project(P)
        goal = xy + rng.uniform(-0.05, 0.05, size=xy.shape)
        L = interaction_matrix(xy, P[:, 2])
        v, e = control(xy, goal, P[:, 2], gain)
        e_new = (project(move_camera(P, v, dt)) - goal).ravel()
        expected = -gain * dt * L @ np.linalg.pinv(L) @ e
        assert np.allclose(e_new - e, expected, rtol=0.02, atol=1e-9), "误差的变化和 -λ·dt·L·L⁺·e 不一致"
        assert np.linalg.norm(e_new) < np.linalg.norm(e), "走一步后误差没有变小"


def _raises_value_error(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def test_depth_is_checked():
    xy = np.array([[0.1, 0.2], [-0.1, 0.0], [0.0, -0.2]])
    good = interaction_matrix(xy, [1.0, 2.0, 3.0])
    assert np.allclose(interaction_matrix(xy, np.array([[1.0], [2.0], [3.0]])), good), "N×1 的 Z 应当和 N 个数等价"
    assert np.allclose(interaction_matrix(xy, 2.0), interaction_matrix(xy, [2.0, 2.0, 2.0])), "一个数应当给所有点共用"
    for bad in (0.0, -1.0, [1.0, -2.0, 3.0], [1.0, 0.0, 3.0], np.inf, [1.0, np.nan, 3.0], [1.0, 2.0], np.ones((3, 2))):
        assert _raises_value_error(lambda: interaction_matrix(xy, bad)), f"Z={bad} 应当报错"
        assert _raises_value_error(lambda: control(xy, xy, bad)), f"control 里 Z={bad} 应当报错"


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print("通过:", name)
    print(f"交互矩阵、控制律、深度检查核对通过（共 {len(tests)} 项）")
