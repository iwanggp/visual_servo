"""核对 PBVS：旋转向量换算、误差的实际变化率、闭环收敛和路线形状、与 IBVS 的速度约定。"""
import numpy as np
import ibvs
from pbvs import (rotvec_to_matrix, matrix_to_rotvec, relative_pose, relative_pose_from_target,
                  control, control_target)

GAIN = 0.5
DT = 0.02

# 场景和 sim/ibvs_points.py 一样：目标相机在原点正上方 0.5 米，朝下看
R_GOAL = rotvec_to_matrix([np.pi, 0, 0])
T_GOAL = np.array([0.0, 0.0, 0.5])
# 一般情况的起点
R_START = (rotvec_to_matrix([0, 0, np.radians(40)]) @ rotvec_to_matrix([np.radians(200), 0, 0])
           @ rotvec_to_matrix([0, np.radians(15), 0]))
T_START = np.array([0.15, -0.10, 0.80])


def step(R, t, vel, dt):
    """相机按自己坐标系里的速度走一小步（和 sim/ibvs_points.py 的积分方式相同）。"""
    return R @ rotvec_to_matrix(vel[3:] * dt), t + R @ vel[:3] * dt


def target_in_cam(R, t):
    """目标坐标系就取世界坐标系：返回它在相机里的位姿。"""
    return R.T, -R.T @ t


def test_rotvec_roundtrip():
    rng = np.random.default_rng(0)
    worst = 0.0
    for angle in [0.0, 1e-9, 1e-4, 0.3, 2.0, np.pi - 1e-4, np.pi - 1e-9, np.pi]:
        for _ in range(20):
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            R = rotvec_to_matrix(angle * u)
            back = matrix_to_rotvec(R)
            assert abs(np.linalg.norm(back) - angle) < 1e-7, f"转角 {angle} 还原得不对"
            # 转角为 π 时轴的正负号不唯一，所以比旋转矩阵而不是比向量
            worst = max(worst, np.abs(rotvec_to_matrix(back) - R).max())
    assert worst < 1e-7
    return worst


def test_relative_pose_two_ways_agree():
    R_rel, t_rel = relative_pose(R_START, T_START, R_GOAL, T_GOAL)
    R_rel2, t_rel2 = relative_pose_from_target(*target_in_cam(R_START, T_START),
                                               *target_in_cam(R_GOAL, T_GOAL))
    assert np.allclose(R_rel, R_rel2) and np.allclose(t_rel, t_rel2)
    # 已经到位时误差和速度都是 0
    vel, e = control(*relative_pose(R_GOAL, T_GOAL, R_GOAL, T_GOAL))
    assert np.allclose(vel, 0) and np.allclose(e, 0)


def test_error_rate_matches_finite_difference():
    """让相机按算出来的速度动一小步，误差的实际变化率应当等于 -λ·e。"""
    dt = 1e-6
    vel, e = control(*relative_pose(R_START, T_START, R_GOAL, T_GOAL), GAIN)
    R2, t2 = step(R_START, T_START, vel, dt)
    _, e2 = control(*relative_pose(R2, t2, R_GOAL, T_GOAL), GAIN)
    dev1 = np.abs((e2 - e) / dt + GAIN * e).max()
    assert dev1 < 1e-5, "control() 的误差变化率不是 -λe"

    goal = target_in_cam(R_GOAL, T_GOAL)
    vel, e = control_target(*target_in_cam(R_START, T_START), *goal, GAIN)
    R2, t2 = step(R_START, T_START, vel, dt)
    _, e2 = control_target(*target_in_cam(R2, t2), *goal, GAIN)
    dev2 = np.abs((e2 - e) / dt + GAIN * e).max()
    assert dev2 < 1e-5, "control_target() 的误差变化率不是 -λe"
    return dev1, dev2


def run(R0, t0, mode, steps=600):
    """闭环跑 12 秒，记录误差、相机位置、目标原点在画面里的位置。"""
    R, t = R0.copy(), t0.copy()
    goal = target_in_cam(R_GOAL, T_GOAL)
    log = {"err": [], "pos": [], "xy": []}
    for _ in range(steps):
        if mode == "straight":
            vel, e = control(*relative_pose(R, t, R_GOAL, T_GOAL), GAIN)
        else:
            vel, e = control_target(*target_in_cam(R, t), *goal, GAIN)
        t_co = target_in_cam(R, t)[1]
        log["err"].append(np.linalg.norm(e))
        log["pos"].append(t.copy())
        log["xy"].append(t_co[:2] / t_co[2])
        R, t = step(R, t, vel, DT)
    return {k: np.array(v) for k, v in log.items()}


def line_deviation(path):
    """一串点偏离“起点到终点的直线”最远有多少。"""
    d = path[-1] - path[0]
    d = d / np.linalg.norm(d)
    off = path - path[0]
    return np.linalg.norm(off - np.outer(off @ d, d), axis=1).max()


def test_closed_loop():
    out = {}
    for mode in ("straight", "target"):
        log = run(R_START, T_START, mode)
        # 误差应当按 exp(-λt) 衰减：12 秒后剩 e^-6 ≈ 0.25%
        ratio = log["err"][-1] / log["err"][0]
        assert abs(ratio / np.exp(-GAIN * DT * 599) - 1) < 0.05, f"{mode}: 衰减速度不对"
        out[mode] = (log["err"][0], log["err"][-1], np.linalg.norm(log["pos"][-1] - T_GOAL),
                     line_deviation(log["pos"]), line_deviation(log["xy"]))
    # control()：相机在空间里走直线；control_target()：目标原点在画面里走直线
    # 后者每步里转动和平移是分开积分的，会留下和步长成正比的小偏差（DT=0.02 时约 7e-5）
    assert out["straight"][3] < 1e-9 and out["target"][4] < 2e-4
    assert out["target"][3] > 5e-3 and out["straight"][4] > 5e-3
    return out


def test_pure_rotation_about_optical_axis():
    """IBVS 出毛病的情况：只差绕光轴转 150 度。PBVS 应当原地转，一点不平移。"""
    out = {}
    for mode in ("straight", "target"):
        log = run(R_GOAL @ rotvec_to_matrix([0, 0, np.radians(150)]), T_GOAL, mode)
        moved = np.linalg.norm(log["pos"] - T_GOAL, axis=1).max()
        assert moved < 1e-9 and log["err"][-1] < 0.01
        out[mode] = (np.degrees(log["err"][0]), np.degrees(log["err"][-1]), moved)
    return out


def test_180_degrees_still_converges():
    """正好差 180 度：转轴正负号任取，但不能卡住。"""
    log = run(R_GOAL @ rotvec_to_matrix([0, 0, np.pi]), T_GOAL, "straight")
    assert log["err"][-1] < 0.01
    return np.degrees(log["err"][-1])


def test_velocity_convention_matches_ibvs():
    """离目标很近时，PBVS 和 IBVS（用真实深度）应当给出几乎一样的相机速度。"""
    square = 0.1 * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=float)
    small = 1e-4 * np.array([1.0, -2.0, 1.5, 0.8, -1.2, 2.0])
    R, t = step(R_GOAL, T_GOAL, small, 1.0)
    P = (square - t) @ R
    v_ibvs, _ = ibvs.control(ibvs.project(P), ibvs.project((square - T_GOAL) @ R_GOAL), P[:, 2], GAIN)
    v_pbvs, _ = control(*relative_pose(R, t, R_GOAL, T_GOAL), GAIN)
    diff = np.linalg.norm(v_ibvs - v_pbvs) / np.linalg.norm(v_pbvs)
    assert diff < 1e-2, "PBVS 和 IBVS 的速度约定不一致"
    return diff


if __name__ == "__main__":
    print(f"旋转向量来回换算：最大偏差 {test_rotvec_roundtrip():.1e}")
    test_relative_pose_two_ways_agree()
    print("相对位姿的两种算法一致；到位时速度为 0")
    d1, d2 = test_error_rate_matches_finite_difference()
    print(f"误差变化率与 -λe 的最大偏差：control {d1:.1e}，control_target {d2:.1e}")
    names = {"straight": "control（相机走直线）", "target": "control_target（目标在画面里走直线）"}
    for mode, (e0, e1, pos, dev_pos, dev_xy) in test_closed_loop().items():
        print(f"一般情况 {names[mode]}：误差 {e0:.3f} -> {e1:.2e}，最终位置偏差 {pos * 1000:.3f} 毫米，"
              f"相机路线偏离直线 {dev_pos * 1000:.3f} 毫米，目标原点画面路线偏离直线 {dev_xy:.2e}")
    for mode, (a0, a1, moved) in test_pure_rotation_about_optical_axis().items():
        print(f"绕光轴转 150 度 {names[mode]}：角度误差 {a0:.1f} -> {a1:.3f} 度，相机最大位移 {moved * 1000:.1e} 毫米")
    print(f"正好差 180 度：12 秒后角度误差 {test_180_degrees_still_converges():.3f} 度")
    print(f"离目标很近时 PBVS 与 IBVS 的速度相对差 {test_velocity_convention_matches_ibvs():.1e}")
    print("PBVS 核对通过")
