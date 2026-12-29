"""核对 joint_map.py：雅可比换算、普通情况、关节限速、关节限位、接近奇异、输入检查。

用 tube_insert_testbed.py 里那台随手定的 7 轴机械臂（不是仿真里那台）。
"""
import numpy as np

from pbvs import matrix_to_rotvec
from joint_map import JointMapParams, camera_twist_to_joint_velocity
from tube_insert_testbed import N, Q_MIN, Q_MAX, camera_pose, camera_jacobian, taught_q

DT = 0.02
V_TEST = np.array([0.02, -0.01, 0.03, 0.05, -0.04, 0.02])


def test_camera_jacobian_matches_finite_difference():
    """jacobian_to_camera_frame 换出来的雅可比，和直接对正运动学做差分得到的相机速度一致。"""
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(20):
        q = rng.uniform(-1.5, 1.5, size=N)
        J = camera_jacobian(q)
        R0, _ = camera_pose(q)
        for i in range(N):
            d = np.zeros(N)
            d[i] = 1e-6
            R1, t1 = camera_pose(q + d)
            R2, t2 = camera_pose(q - d)
            num = np.concatenate([R0.T @ (t1 - t2), matrix_to_rotvec(R2.T @ R1)]) / 2e-6
            worst = max(worst, np.abs(num - J[:, i]).max())
    assert worst < 1e-8, "相机雅可比和差分对不上"
    return worst


def test_exact_when_far_from_singularity_and_limits():
    q = taught_q()
    J = camera_jacobian(q)
    qd, info = camera_twist_to_joint_velocity(V_TEST, J, q, Q_MIN, Q_MAX, 1.0, DT)
    assert info.scale == 1.0 and info.limiting_kind == "none" and info.damping == 0.0
    assert np.abs(J @ qd - V_TEST).max() < 1e-12 and info.twist_error < 1e-12
    # 7 个关节里取的是关节速度最小的那个解
    assert np.linalg.norm(qd) <= np.linalg.norm(qd + (np.eye(N) - np.linalg.pinv(J) @ J) @ np.ones(N))
    # 关节数不是 7 也能用（这里砍掉最后一个关节，6×6）
    qd6, _ = camera_twist_to_joint_velocity(V_TEST, J[:, :6], q[:6], Q_MIN[:6], Q_MAX[:6], 1.0, DT)
    assert np.abs(J[:, :6] @ qd6 - V_TEST).max() < 1e-12
    return info.sigma_min, np.abs(qd).max()


def test_speed_limit_scales_uniformly():
    q = taught_q()
    J = camera_jacobian(q)
    qd_free, _ = camera_twist_to_joint_velocity(V_TEST * 50, J, q, Q_MIN, Q_MAX, 1e9, DT)
    qd_max = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
    qd, info = camera_twist_to_joint_velocity(V_TEST * 50, J, q, Q_MIN, Q_MAX, qd_max, DT)
    assert np.all(np.abs(qd) <= qd_max + 1e-12), "关节速度超过上限"
    assert info.limiting_kind == "speed" and 0 < info.scale < 1
    assert abs(abs(qd[info.limiting_joint]) - qd_max[info.limiting_joint]) < 1e-12, "最紧的那个关节应当正好顶在上限"
    # 方向不变：发出去的相机速度 = 要求的 × scale
    assert np.abs(info.v_cam - V_TEST * 50 * info.scale).max() < 1e-12
    return np.abs(qd_free).max(), info.scale


def test_position_limit():
    """一直朝一个关节的限位方向走：停在离限位 limit_margin 处，不越过；反方向不受影响。"""
    p = JointMapParams()
    q = taught_q()
    j = 3
    q_max = Q_MAX.copy()
    q_max[j] = q[j] + 0.15
    direction = camera_jacobian(q)[:, j] * 0.3       # 这个相机速度主要靠第 j 个关节往正方向转
    closest, scales = np.inf, []
    for _ in range(1000):
        qd, info = camera_twist_to_joint_velocity(direction, camera_jacobian(q), q, Q_MIN, q_max, 1.0, DT, p)
        q = q + qd * DT
        closest = min(closest, q_max[j] - q[j])
        scales.append(info.scale)
    assert closest >= p.limit_margin - 1e-9, "越过了限位前的留量"
    assert closest < p.limit_margin + 1e-3, "应当能一直走到留量边上"
    assert scales[-1] < 1e-3 and info.limiting_kind == "position" and info.limiting_joint == j
    # 反方向：不被压低
    _, back = camera_twist_to_joint_velocity(-direction, camera_jacobian(q), q, Q_MIN, q_max, 1.0, DT, p)
    assert back.scale == 1.0
    # 已经在限位外面（比如起点就超了）：朝外走的速度是 0，朝里走不受影响
    q_out = q.copy()
    q_out[j] = q_max[j] + 0.01
    qd_out, info_out = camera_twist_to_joint_velocity(direction, camera_jacobian(q_out), q_out, Q_MIN, q_max, 1.0,
                                                      DT, p)
    assert np.all(qd_out == 0) and info_out.scale == 0
    _, info_in = camera_twist_to_joint_velocity(-direction, camera_jacobian(q_out), q_out, Q_MIN, q_max, 1.0, DT, p)
    assert info_in.scale == 1.0
    return closest, scales[0]


def singular_elbow():
    """这台臂的肘关节（第 4 个）转到某个角度时手臂伸直、雅可比掉秩。用三分法把这个角度找出来。"""
    q = taught_q()

    def sigma(elbow):
        q[3] = elbow
        return np.linalg.svd(camera_jacobian(q))[1][-1]
    lo, hi = 0.3, 0.6
    for _ in range(200):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if sigma(a) < sigma(b):
            hi = b
        else:
            lo = a
    return 0.5 * (lo + hi)


def test_near_singularity():
    """肘关节越靠近伸直的角度，不加阻尼的解越大；加了阻尼的不随之变大。"""
    p = JointMapParams()
    off = JointMapParams(sigma_threshold=0.0, damping_max=0.0)
    q = taught_q()
    q_s = singular_elbow()
    rows = []
    for away in (1.0, 0.3, 0.1, 0.03, 0.01, 0.001, 0.0):
        q[3] = q_s + away
        J = camera_jacobian(q)
        # 取最难走的那个方向（最小奇异值对应的相机速度方向），大小 0.05
        U, S, _ = np.linalg.svd(J)
        v = 0.05 * U[:, -1]
        qd, info = camera_twist_to_joint_velocity(v, J, q, Q_MIN, Q_MAX, 1e9, DT, p)
        raw = np.abs(camera_twist_to_joint_velocity(v, J, q, Q_MIN, Q_MAX, 1e9, DT, off)[0]).max()
        rows.append((away, info.sigma_min, raw, np.abs(qd).max(), info.damping, info.twist_error))
        assert np.all(np.isfinite(qd))
        # 阻尼最小二乘的上界：|q̇| ≤ |v| / (2μ)
        if info.damping > 0:
            assert np.linalg.norm(qd) <= 0.05 / (2 * info.damping) + 1e-12
        # 加上限速以后，关节速度不超过上限
        qd_lim, _ = camera_twist_to_joint_velocity(v, J, q, Q_MIN, Q_MAX, 1.0, DT, p)
        assert np.abs(qd_lim).max() <= 1.0 + 1e-12
    assert rows[0][4] == 0.0 and rows[0][5] < 1e-12, "离奇异远的时候不应当加阻尼"
    assert rows[-1][1] < 1e-4 and abs(rows[-1][4] - p.damping_max) < 1e-5, "正好奇异时阻尼应当最大"
    assert rows[-2][2] > 50 * rows[-2][3], "靠近奇异时，加阻尼应当明显比不加小"
    assert max(r[3] for r in rows) < 1.0, "这组数里加阻尼后的关节速度都应当在 1 弧度/秒以内"
    return rows


def test_bad_input_raises():
    q = taught_q()
    J = camera_jacobian(q)
    bad = [
        dict(v_cam=np.zeros(5)), dict(J=J[:5]), dict(q=q[:6]), dict(qd_max=np.ones(3)), dict(qd_max=0.0),
        dict(dt=0.0), dict(v_cam=np.full(6, np.nan)), dict(q_max=Q_MIN),
    ]
    for change in bad:
        args = dict(v_cam=V_TEST, J=J, q=q, q_min=Q_MIN, q_max=Q_MAX, qd_max=1.0, dt=DT)
        args.update(change)
        try:
            camera_twist_to_joint_velocity(**args)
        except ValueError:
            continue
        raise AssertionError(f"应当报错：{list(change)}")
    return len(bad)


if __name__ == "__main__":
    print(f"相机雅可比与差分的最大偏差：{test_camera_jacobian_matches_finite_difference():.1e}")
    s, m = test_exact_when_far_from_singularity_and_limits()
    print(f"普通情况（最小奇异值 {s:.3f}）：J·q̇ 等于要求的相机速度，最大关节速度 {m:.3f} 弧度/秒")
    free, scale = test_speed_limit_scales_uniformly()
    print(f"关节限速：不限时最大关节速度 {free:.2f} 弧度/秒，限速后整体缩到 {scale:.3f}，相机速度方向不变")
    closest, first = test_position_limit()
    print(f"关节限位：一直朝限位走 20 秒，离限位最近 {closest:.4f} 弧度（留量 0.02）；"
          f"起步时 scale = {first:.2f}，最后是 0；反方向不受影响")
    print(f"接近奇异（肘关节在 {singular_elbow():.4f} 弧度处手臂伸直），沿最难走的方向要 0.05 的相机速度：")
    print("    离奇异多远(弧度)  最小奇异值   不加阻尼的最大关节速度   加阻尼后   阻尼   相机速度相对误差")
    for elbow, sig, raw, damped, mu, err in test_near_singularity():
        print(f"    {elbow:14.3f}   {sig:9.2e}   {raw:20.2e}   {damped:8.3f}   {mu:.3f}   {err:.3f}")
    print(f"输入检查：{test_bad_input_raises()} 种错误输入都报 ValueError")
    print("joint_map 核对通过")
