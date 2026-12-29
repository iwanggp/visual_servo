"""核对插试管流程 tube_insert.py。

闭环用 tube_insert_testbed.py 里的假世界：7 轴机械臂的运动学是真算的，试管和架子之间没有物理。
文中“真实的”横向偏差、深度、倾角、孔壁余量都是用假世界里的真值算的，不是控制器自己估的。

第 1 ~ 10 组用 InsertParams 的默认值（插深 30 毫米）。
第 11 组用协调人转来的仿真场景尺寸和参数（插深 60 毫米、精对准 0.5 毫米 / 0.5 度）。
"""
import numpy as np

from pbvs import rotvec_to_matrix, matrix_to_rotvec
from joint_map import JointMapParams
from tube_insert import (InsertParams, TubeInsertController, tip_errors, tip_servo_twist,
                         camera_motion_from_joints)
from tube_insert_testbed import (DT, N, Q_MAX, TUBE_IN_CAM, HOLE_IN_TAG, Rack, run, taught_q, camera_jacobian,
                                 compose_hole, measure_pixel, measure_direct, wall_margin, true_errors,
                                 independent_errors,
                                 TUBE_RADIUS, HOLE_RADIUS)

DEG = np.pi / 180
RACK = Rack(0.03, -0.03, 10 * DEG)          # 大多数测试用的那个架子偏差
CORNERS = [Rack(0.03, 0.03, 10 * DEG), Rack(0.03, -0.03, -10 * DEG), Rack(-0.03, 0.03, -10 * DEG),
           Rack(-0.03, -0.03, 10 * DEG)]


def phases(log):
    """阶段依次经过了哪些。"""
    ph = log["phase"]
    return [ph[0]] + [b for a, b in zip(ph, ph[1:]) if a != b]


def before(log, phase):
    """第一次进入 phase 之前的帧下标；没进过就是全部。"""
    n = log["phase"].index(phase) if phase in log["phase"] else len(log["phase"])
    return range(n)


def scene_params(**kw):
    """仿真实际用的参数（tube-insert-sim 的 sim/tube_insert/config.py 里的 INSERT_PARAMS）。"""
    d = dict(insert_depth=0.060, hover_height=0.02, align_lat_tol=0.0005, align_tilt_tol=0.5 * DEG,
             insert_lat_pause=0.0006, insert_lat_abort=0.0008, insert_blind_time_max=10.0)
    d.update(kw)
    return InsertParams(**d)


# ---------- 1. 速度指令本身 ----------
def test_tip_twist_matches_finite_difference():
    """把算出的相机速度真的走一小步：管尖速度 = -λ·(管尖 - 目标点) + 轴向速度·孔轴，倾角按 -λ 衰减。"""
    rng = np.random.default_rng(1)
    gain, h = 0.8, 1e-6
    worst_e = worst_t = 0.0
    for _ in range(50):
        tube = (rotvec_to_matrix(rng.normal(scale=0.5, size=3)), rng.normal(scale=0.1, size=3))
        hole = (rotvec_to_matrix(rng.normal(scale=0.5, size=3)), rng.normal(scale=0.1, size=3) + [0, 0, 0.3])
        a_h = hole[0][:, 2]
        goal = hole[1] - 0.02 * a_h
        speed = rng.uniform(-0.02, 0.02)
        v = tip_servo_twist(goal, a_h, tube, gain, axial_speed=speed)
        # 相机按 v 走 h 秒：世界里不动的点和方向在相机系里的新坐标
        dR, dp = rotvec_to_matrix(v[3:] * h), v[:3] * h
        goal2, centre2 = dR.T @ (goal - dp), dR.T @ (hole[1] - dp)
        e0, e1 = tube[1] - goal, tube[1] - goal2
        rate = (dR @ e1 - e0) / h                       # 换回同一个坐标系再求变化率
        worst_e = max(worst_e, np.linalg.norm(rate - (-gain * e0 + speed * a_h)))
        tilt0 = independent_errors(hole, tube)[2]
        tilt1 = independent_errors((dR.T @ hole[0], centre2), tube)[2]
        worst_t = max(worst_t, abs((tilt1 - tilt0) / h + gain * tilt0))
    assert worst_e < 1e-5 and worst_t < 1e-5
    # 速度上限
    tube, hole_t = TUBE_IN_CAM, np.array([0.3, 0.2, 0.5])
    v = tip_servo_twist(hole_t, rotvec_to_matrix([1.0, 0, 0])[:, 2], tube, 5.0, v_max=0.05, w_max=0.3)
    tip_vel = v[:3] + np.cross(v[3:], tube[1])
    assert abs(np.linalg.norm(tip_vel) - 0.05) < 1e-12 and abs(np.linalg.norm(v[3:]) - 0.3) < 1e-12
    return worst_e, worst_t


def test_dead_reckoning_accuracy():
    """不看码、只靠关节角之差推算：机械臂乱走 5 秒以后，推算出来的码位姿和真值差多少。"""
    rack = Rack()
    rows = []
    for speed in (0.05, 0.2, 0.5):              # 关节速度的量级，弧度/秒
        phase = np.random.default_rng(2).uniform(0, 6, N)
        q = taught_q()
        R, t = rack.tag_in_cam(q)
        J_prev = camera_jacobian(q)
        moved = 0.0
        for k in range(250):
            qd = speed * np.sin(0.02 * k * np.arange(1, N + 1) + phase)
            q_new = q + qd * DT
            J = camera_jacobian(q_new)
            dR, dp = camera_motion_from_joints(J_prev, J, q, q_new)
            R, t = dR.T @ R, dR.T @ (t - dp)
            moved += np.linalg.norm(dp)
            q, J_prev = q_new, J
        R_true, t_true = rack.tag_in_cam(q)
        angle = np.degrees(np.linalg.norm(matrix_to_rotvec(R_true.T @ R)))
        rows.append((speed, moved, np.linalg.norm(t - t_true), angle))
    assert rows[0][2] < 1e-5 and rows[1][2] < 1e-4, "慢速时推算的漂移应当很小"
    return rows


# ---------- 2. 正常收敛 ----------
def test_normal_insertion():
    """架子偏到 ±3 厘米、±10 度的四个角，外加一个带 2 度倾斜的：都插到深度，下插途中管壁没有碰孔壁。"""
    p = InsertParams()
    rows = []
    for rack in [Rack()] + CORNERS + [Rack(0.03, -0.03, 10 * DEG, 2 * DEG, -2 * DEG)]:
        ctrl = TubeInsertController(p)
        log, out = run(ctrl, rack)
        assert out.status == "done" and out.reason == "", f"没有插到位：{out.status} {out.reason}"
        assert phases(log) == ["approach", "align", "insert", "done"]
        lat, depth, tilt = log["lateral"][-1], log["depth"][-1], log["tilt"][-1]
        assert lat < 1e-4 and tilt < 0.05 * DEG and abs(depth - p.insert_depth) <= p.depth_tol + 1e-5
        assert np.all(out.qd == 0)
        margin = min(log["margin_top"])
        assert margin > 0.9e-3, "下插途中管壁离孔壁应当还有余量"
        assert all(log["in_view"]), "这个相机装法下码应当一直在画面里"
        rows.append((out.t_total, log["lateral"][0], log["tilt"][0], lat, depth, tilt, margin))
        # 结束以后再调用：一直是 0，状态不变
        again = ctrl.step(rack.tag_in_cam(log["q"][-1]), HOLE_IN_TAG, TUBE_IN_CAM, camera_jacobian(log["q"][-1]),
                          log["q"][-1], -Q_MAX, Q_MAX, 1.0, DT)
        assert again.status == "done" and np.all(again.qd == 0) and again.t_total == out.t_total
    return rows


# ---------- 3. 门槛没满足时不下插 ----------
def test_no_descent_before_gate():
    p = InsertParams()
    worst_depth = -np.inf
    for rack in CORNERS:
        log, out = run(TubeInsertController(p), rack)
        i = log["phase"].index("insert")
        # 转入下插的那一帧和它之前共 align_hold_frames 帧：都看到码，真实偏差都在门槛里
        for k in range(i - p.align_hold_frames + 1, i + 1):
            assert log["seen"][k] and log["lateral"][k] < p.align_lat_tol and log["tilt"][k] < p.align_tilt_tol
            assert abs(log["depth"][k] + p.hover_height) < p.align_height_tol
        # 在那之前从来没有低于对准高度（留 align_height_tol），也没有发过下插
        worst_depth = max(worst_depth, max(log["depth"][k] for k in range(i)))
        assert not any(log["descending"][k] for k in range(i))
    assert worst_depth < -p.hover_height + p.align_height_tol

    # 对不准：架子一直在晃（±5 毫米、1 赫兹），门槛连续 10 帧满足不了 -> 精对准超时，原地停下，没下插
    def shaking(amp, hz):
        return lambda k, log: RACK.shifted([amp * np.sin(2 * np.pi * hz * k * DT), 0, 0])
    log, out = run(TubeInsertController(p), RACK, rack_at=shaking(0.005, 1.0))
    assert out.status == "failed" and out.reason == "timeout_align" and not out.retreated
    assert "insert" not in log["phase"] and not any(log["descending"]) and np.all(out.qd == 0)
    shake_depth = max(log["depth"])
    assert shake_depth < -p.hover_height + p.coarse_height_tol
    # 已知的局限（不是想要的行为，只记录）：晃得小（±2 毫米、1 赫兹）时，滤波后的估计值有 0.2 秒落在门槛里，
    # 门槛就过了，而这时真实偏差并不在门槛里。算法假设架子是静止的。
    log2, out2 = run(TubeInsertController(p), RACK, rack_at=shaking(0.002, 1.0))
    small = None
    if "insert" in log2["phase"]:
        i = log2["phase"].index("insert")
        small = (out2.status, out2.reason, log2["lateral"][i], min(log2["margin_top"]))
    return worst_depth, shake_depth, out.t_total, max(log["hold"]), small


def test_lift_before_lateral_move():
    """起点很低（管尖在孔口上方 2 毫米）又偏了 3 厘米：先抬高，抬到 min_clearance 以上才横移。"""
    p = InsertParams()
    q = taught_q()
    # 先在示教架子上把管尖降到孔口上方 2 毫米（借用控制器的悬停功能）
    log, _ = run(TubeInsertController(InsertParams(hover_height=0.002, align_hold_frames=10 ** 9, align_timeout=6.0)),
                 Rack(), q0=q)
    q_low = log["q"][-1]
    assert abs(true_errors(Rack(), q_low)[1] + 0.002) < 1e-4
    rack = Rack(0.03, 0, 0)
    lat0 = true_errors(rack, q_low)[0]
    log, out = run(TubeInsertController(p), rack, q0=q_low)
    assert out.status == "done"
    low = [k for k in range(len(log["depth"])) if log["depth"][k] > -p.min_clearance and log["phase"][k] == "approach"]
    drift = max(abs(log["lateral"][k] - lat0) for k in low)
    assert len(low) > 5 and drift < 2e-4, "还没抬够高就横移了"
    return len(low) * DT, drift


# ---------- 4. 码丢失 ----------
def test_tag_lost():
    p = InsertParams()
    res = {}
    # (a) 从头到尾没看到码：不动，lost_time_max 之后失败
    log, out = run(TubeInsertController(p), RACK, visible=lambda k, log: False)
    assert out.status == "failed" and out.reason == "tag_lost" and phases(log) == ["approach", "failed"]
    assert np.abs(np.array(log["qd"])).max() == 0 and np.isnan(out.lateral)
    assert abs(out.t_total - p.lost_time_max) < 2 * DT
    res["never"] = out.t_total
    # (b) 粗对准途中丢 0.3 秒（短于 lost_time_max）：靠推算继续走，照样插到位
    log, out = run(TubeInsertController(p), RACK, visible=lambda k, log: not 25 <= k < 40)
    assert out.status == "done" and log["lateral"][-1] < 1e-4
    moved = np.linalg.norm(log["q"][40] - log["q"][25])
    assert moved > 1e-3, "丢码的这段时间里应当还在走"
    res["short"] = (log["lateral"][-1], moved)
    # (c) 粗对准途中丢了再也没回来：停下，原因 tag_lost，没有往下走
    log, out = run(TubeInsertController(p), RACK, visible=lambda k, log: k < 25)
    assert out.status == "failed" and out.reason == "tag_lost" and "insert" not in log["phase"]
    assert abs(out.t_total - (25 * DT + p.lost_time_max)) < 2 * DT and np.all(out.qd == 0)
    assert max(log["depth"]) < -p.hover_height
    res["approach"] = out.t_total
    # (d) 到了对准位置但那里看不到码（离孔口上方 2.5 厘米以内就看不到）：进不了下插
    log, out = run(TubeInsertController(p), RACK,
                   visible=lambda k, log: not log["depth"] or log["depth"][-1] < -0.025)
    assert out.status == "failed" and out.reason == "tag_lost" and "insert" not in log["phase"]
    res["hover"] = max(log["depth"])
    # (e) 一进入下插就看不到码：靠推算盲插到底
    log, out = run(TubeInsertController(p), RACK,
                   visible=lambda k, log: not log["phase"] or log["phase"][-1] != "insert")
    assert out.status == "done"
    blind = sum(1 for ph, s in zip(log["phase"], log["seen"]) if ph == "insert" and not s) * DT
    assert log["lateral"][-1] < 1e-4 and abs(log["depth"][-1] - p.insert_depth) < p.depth_tol + 1e-4
    assert min(log["margin_top"]) > 0.9e-3
    res["blind"] = (blind, log["lateral"][-1], log["depth"][-1], min(log["margin_top"]))
    # (f) 同上，但只允许盲插 1 秒：退回到孔口上方，失败
    log, out = run(TubeInsertController(InsertParams(insert_blind_time_max=1.0)), RACK,
                   visible=lambda k, log: not log["phase"] or log["phase"][-1] not in ("insert", "retreat"))
    assert out.status == "failed" and out.reason == "tag_lost" and out.retreated
    assert phases(log) == ["approach", "align", "insert", "retreat", "failed"]
    assert log["depth"][-1] < -p.hover_height + p.align_height_tol + 1e-4 and np.all(out.qd == 0)
    res["blind_limit"] = (max(log["depth"]), log["depth"][-1])
    # (g) 精对准时码时有时无（每 3 帧看到 2 帧）：数的是看到码的帧，照样能过
    log, out = run(TubeInsertController(p), RACK, visible=lambda k, log: k % 3 != 0)
    assert out.status == "done"
    res["flicker"] = out.t_total
    return res


# ---------- 5. 架子在下插途中被推动 ----------
def run_pushed(shift, blind_frames):
    """管尖降到孔口上方 1 厘米时架子被推 shift。blind_frames > 0 表示下插开始后码看不到、被推之后再过这么多帧才看到。"""
    state = {"rack": RACK, "k": None}

    def rack_at(k, log):
        if state["k"] is None and log["depth"] and log["depth"][-1] > -0.01:
            state["rack"], state["k"] = RACK.shifted(shift), k
        return state["rack"]

    def visible(k, log):
        if not blind_frames or not log["phase"] or log["phase"][-1] not in ("insert", "retreat"):
            return True
        return state["k"] is not None and k >= state["k"] + blind_frames
    return run(TubeInsertController(InsertParams()), RACK, rack_at=rack_at, visible=visible)


def test_rack_pushed_during_insertion():
    p = InsertParams()
    res = {}
    # 推 8 毫米，一直看得到码：测量和推算差太多 -> measurement_jump，退回
    log, out = run_pushed([0.008, 0, 0], 0)
    assert out.status == "failed" and out.reason == "measurement_jump" and out.retreated
    assert max(log["depth"]) < 0, "发现得够早的话管尖不应当进孔"
    res["jump_seen"] = max(log["depth"])
    # 推 8 毫米，当时看不到码，0.5 秒后才重新看到
    log, out = run_pushed([0.008, 0, 0], 25)
    assert out.status == "failed" and out.reason == "measurement_jump" and out.retreated
    res["jump_blind"] = max(log["depth"])
    # 推 2 毫米（比 jump_pos 小），看得到码：暂停下降、修正、再继续，最后插到位
    log, out = run_pushed([0.002, 0, 0], 0)
    paused = sum(1 for ph, d in zip(log["phase"], log["descending"]) if ph == "insert" and not d) * DT
    assert out.status == "done" and log["lateral"][-1] < 1e-4 and paused > 0.2
    # 管尖进孔以后（深度 > 0）真实横向偏差已经修回来了
    in_hole = [l for l, d in zip(log["lateral"], log["depth"]) if d > 0]
    assert max(in_hole) < p.align_lat_tol
    res["small"] = (paused, max(in_hole))
    return res


# ---------- 6. 超时 ----------
def test_timeouts():
    res = {}
    log, out = run(TubeInsertController(InsertParams(approach_timeout=1.0)), RACK)
    assert out.status == "failed" and out.reason == "timeout_approach" and not out.retreated
    assert phases(log) == ["approach", "failed"] and np.all(out.qd == 0) and abs(out.t_total - 1.0) < 2 * DT
    res["approach"] = out.t_total
    log, out = run(TubeInsertController(InsertParams(align_timeout=0.1)), RACK)
    assert out.status == "failed" and out.reason == "timeout_align" and "insert" not in log["phase"]
    res["align"] = out.t_total
    p = InsertParams(insert_timeout=3.0)
    log, out = run(TubeInsertController(p), RACK)
    assert out.status == "failed" and out.reason == "timeout_insert" and out.retreated
    assert phases(log) == ["approach", "align", "insert", "retreat", "failed"]
    assert log["depth"][-1] < -p.hover_height + p.align_height_tol + 1e-4
    res["insert"] = (max(log["depth"]), log["depth"][-1])
    # 退回也超时：原地停下，原因还是原来的，retreated 是 False
    log, out = run(TubeInsertController(InsertParams(insert_timeout=3.0, retreat_timeout=0.2)), RACK)
    assert out.status == "failed" and out.reason == "timeout_insert" and not out.retreated and np.all(out.qd == 0)
    res["retreat"] = log["depth"][-1]
    return res


# ---------- 7. 关节限速、限位、接近奇异（闭环） ----------
def test_joint_speed_limit_closed_loop():
    """关节速度上限压到 0.005 弧度/秒：每一帧的指令都不超，慢但还是插到位，也没有被误判成卡住。"""
    p = InsertParams(approach_timeout=200, align_timeout=100, insert_timeout=300)
    log, out = run(TubeInsertController(p), RACK, qd_max=0.005, steps=20000)
    peak = np.abs(np.array(log["qd"])).max()
    assert peak <= 0.005 + 1e-12 and min(log["scale"]) < 0.1
    assert out.status == "done" and log["lateral"][-1] < 1e-4
    return peak, min(log["scale"]), out.t_total


def test_joint_limit_closed_loop():
    """第 2 个关节的上限设在路上：走到离限位 limit_margin 处走不动，0.5 秒后以 joint_limit 停下。"""
    p = InsertParams()
    q0 = taught_q()
    free, _ = run(TubeInsertController(p), RACK)
    travel = np.array(free["q"])[:, 1].max() - q0[1]
    q_max = Q_MAX.copy()
    q_max[1] = q0[1] + 0.08
    assert travel > 0.08, "这个限位应当确实挡在路上"
    log, out = run(TubeInsertController(p), RACK, q_max=q_max)
    assert out.status == "failed" and out.reason == "joint_limit" and "insert" not in log["phase"]
    closest = q_max[1] - np.array(log["q"])[:, 1].max()
    assert closest >= p.joint.limit_margin - 1e-9 and np.all(out.qd == 0)
    return travel, closest, out.t_total, log["lateral"][-1]


def test_near_singular_closed_loop():
    """架子放到够不着的地方（码假设一直看得到）：手臂伸直，接近奇异。

    有阻尼：关节速度不冲到上限，0.5 秒后以 singular 停下。
    关掉阻尼作对比：关节速度顶到上限（1 弧度/秒），一直耗到粗对准超时。
    """
    far = Rack(0.25, 0, 0)
    log, out = run(TubeInsertController(InsertParams()), far, visible=lambda k, log: True)
    assert out.status == "failed" and out.reason == "singular" and "insert" not in log["phase"]
    peak = np.abs(np.array(log["qd"])).max()
    assert peak < 1.0 and max(log["damping"]) > 0 and np.all(out.qd == 0)
    off = InsertParams(joint=JointMapParams(sigma_threshold=0.0, damping_max=0.0))
    log2, out2 = run(TubeInsertController(off), far, visible=lambda k, log: True)
    peak2 = np.abs(np.array(log2["qd"])).max()
    assert out2.reason == "timeout_approach" and peak2 > 0.999
    saturated = np.mean(np.abs(np.array(log2["qd"])).max(axis=1) > 0.999)
    return (out.t_total, peak, min(log["sigma"])), (out2.t_total, peak2, saturated)


# ---------- 8. 接触保护 ----------
def push_back(newtons):
    """被卡住时架子顶回来的力：沿孔轴反方向，大小 newtons。"""
    return lambda k, log, blocked, a_h: -newtons * a_h if blocked else np.zeros(3)


def test_contact_force():
    p = InsertParams()
    res = {}
    # 管尖顶在孔沿上（深度 0.5 毫米处再也下不去），力 8 牛 > 5 牛：contact_frames 帧后退回
    log, out = run(TubeInsertController(p), RACK, block_depth=0.0005, force=push_back(8.0))
    assert out.status == "failed" and out.reason == "contact_force" and out.retreated
    t_block = log["blocked"].index(True)
    t_stop = log["phase"].index("retreat")
    assert t_stop - t_block <= p.contact_frames
    assert phases(log) == ["approach", "align", "insert", "retreat", "failed"]
    res["insert"] = ((t_stop - t_block) * DT, max(log["depth"]), log["depth"][-1])
    # 力 3 牛 < 5 牛：大力这一条不触发。
    # 加了“小力持续接触”以后，默认参数下它先触发（5 帧，比卡住判断的 0.34 秒早）：
    log, out = run(TubeInsertController(p), RACK, block_depth=0.0005, force=push_back(3.0))
    assert out.reason == "contact_sustained" and out.retreated
    # 关掉小力检查，就和原来一样由“卡住”那一条兜底（原来这里的断言）：
    log, out = run(TubeInsertController(InsertParams(soft_contact_force=None)), RACK, block_depth=0.0005,
                   force=push_back(3.0))
    assert out.reason == "jammed"
    # 只有一帧的尖峰（20 牛）：不算
    log, out = run(TubeInsertController(p), RACK,
                   force=lambda k, log, b, a_h: 20.0 * a_h if k == 300 else np.zeros(3))
    assert out.status == "done"
    # 粗对准途中碰到东西（第 30 帧起一直有 8 牛的横向力）：原地停下
    log, out = run(TubeInsertController(p), RACK,
                   force=lambda k, log, b, a_h: np.array([8.0, 0, 0]) if k >= 30 else np.zeros(3))
    assert out.status == "failed" and out.reason == "contact_force" and not out.retreated
    assert phases(log) == ["approach", "failed"] and len(log["phase"]) == 30 + p.contact_frames
    res["approach"] = out.t_total

    # 退回时被拽住（力沿孔轴指向孔里 8 牛）：原地停下，不硬拔
    def stuck(k, log, blocked, a_h):
        if log["phase"] and log["phase"][-1] == "retreat":
            return 8.0 * a_h
        return -8.0 * a_h if blocked else np.zeros(3)
    log, out = run(TubeInsertController(p), RACK, block_depth=0.010, force=stuck)
    assert out.status == "failed" and out.reason == "contact_force" and not out.retreated and np.all(out.qd == 0)
    assert log["depth"][-1] > 0.008, "应当停在被卡住的地方附近"
    res["stuck"] = (log["depth"][-1], sum(1 for ph in log["phase"] if ph == "retreat") * DT)
    # 退回刚开始时还压着孔沿（力沿孔轴指向孔外）不算被拽住，上面第一个例子已经退到位了
    return res


def test_jam_without_force_signal():
    p = InsertParams()
    res = {}
    # 没有力信号，管尖顶在孔沿上：jam_time 之后判为卡住，退回
    log, out = run(TubeInsertController(p), RACK, block_depth=0.0005)
    assert out.status == "failed" and out.reason == "jammed" and out.retreated
    t_block, t_stop = log["blocked"].index(True), log["phase"].index("retreat")
    pushed = (t_stop - t_block) * DT * p.insert_speed        # 这段时间里指令还想往下走多少
    assert (t_stop - t_block) * DT < p.jam_time + 0.2
    res["rim"] = ((t_stop - t_block) * DT, pushed, max(log["depth"]))
    # 插到一半（深度 15 毫米）卡住
    log, out = run(TubeInsertController(p), RACK, block_depth=0.015)
    assert out.reason == "jammed" and out.retreated and log["depth"][-1] < -p.hover_height + p.align_height_tol + 1e-4
    res["middle"] = max(log["depth"])
    # 不应当误判的三种“慢”：
    # 1) 机械臂跟踪速度指令有一阶滞后（时间常数 0.1、0.3 秒）
    for lag in (0.1, 0.3):
        log, out = run(TubeInsertController(p), RACK, lag=lag)
        assert out.status == "done", f"滞后 {lag} 秒被误判：{out.reason}"
        res[f"lag{lag}"] = (log["depth"][-1], log["lateral"][-1])
    # 2) 关节限速压得很低：见 test_joint_speed_limit_closed_loop（那里也没有 jammed）
    # 3) 横向暂停：见 test_rack_pushed_during_insertion 推 2 毫米的那个（暂停了也没有 jammed）
    # 4) 下插途中接近奇异、阻尼把速度压低：比的是阻尼之后的指令，这里直接核对这一点
    ctrl = TubeInsertController(p)
    log, out = run(ctrl, RACK, steps=350)
    assert log["phase"][-1] == "insert"
    q = log["q"][-1] + log["qd"][-1] * DT
    J = camera_jacobian(q)
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    J_sing = U @ np.diag(np.where(S > 0.3, S, 1e-4)) @ Vt       # 人为把雅可比捏成接近奇异的
    slow = 0
    for _ in range(100):
        out = ctrl.step(RACK.tag_in_cam(q), HOLE_IN_TAG, TUBE_IN_CAM, J_sing, q, -Q_MAX, Q_MAX, 1.0, DT)
        assert out.reason not in ("jammed", "no_progress"), "阻尼造成的慢被误判成卡住"
        slow += out.joint.damping > 0
        q = q + out.qd * DT
    assert slow == 100
    res["damped"] = out.reason
    return res


# ---------- 9. 孔口处的横向偏差 ----------
def test_lateral_at_mouth():
    """管尖正好在孔轴上、深 60 毫米，但管歪了 1 度：管尖处偏差是 0，孔口处偏差约 1.05 毫米，按后者判。"""
    hole = (np.eye(3), np.array([0.0, 0.0, 0.3]))
    tube = (rotvec_to_matrix([1 * DEG, 0, 0]), np.array([0.0, 0.0, 0.36]))
    lateral, depth, tilt, mouth = tip_errors(hole, tube)
    assert lateral < 1e-12 and abs(depth - 0.06) < 1e-12 and abs(tilt - 1 * DEG) < 1e-12
    assert abs(mouth - 0.06 * np.tan(1 * DEG)) < 1e-9
    top, mid = wall_margin(hole, tube)
    # 没进孔时两个量相等
    above = tip_errors(hole, (tube[0], np.array([0.001, 0.0, 0.29])))
    assert above[3] == above[0]
    # 余量表：深 60 毫米时，管尖处偏差 L、倾角 θ（往让孔口处偏得更多的那一侧歪）-> 还剩多少
    table = []
    for lat_mm in (0.0, 0.5, 1.0):
        for tilt_deg in (0.0, 0.5, 1.0):
            t = (rotvec_to_matrix([tilt_deg * DEG, 0, 0]), np.array([0.0, lat_mm * 1e-3, 0.36]))
            table.append((lat_mm, tilt_deg, tip_errors(hole, t)[3], wall_margin(hole, t)[0], wall_margin(hole, t)[1]))
    return mouth, top, mid, table


def test_tip_errors_against_independent_formula():
    """tip_errors 和测试台里另写的一份（先换到孔系再算）在随机位姿上对得上，包括倾角很大的情况。"""
    rng = np.random.default_rng(5)
    worst, big_tilt = 0.0, 0
    for i in range(400):
        scale = 0.3 if i < 200 else 2.0                 # 后一半倾角很大，会走到 cos(倾角) ≤ 0.1 的分支
        tube = (rotvec_to_matrix(rng.normal(scale=scale, size=3)), rng.normal(scale=0.05, size=3))
        hole = (rotvec_to_matrix(rng.normal(scale=scale, size=3)), rng.normal(scale=0.05, size=3))
        a, b = tip_errors(hole, tube), independent_errors(hole, tube)
        worst = max(worst, max(abs(x - y) for x, y in zip(a, b)))
        if a[1] > 0 and a[2] > np.arccos(0.1):
            big_tilt += 1
            assert a[3] == a[0], "管几乎横着时（cos 倾角 ≤ 0.1）孔口处偏差不再外推，等于管尖处偏差"
    assert worst < 1e-12 and big_tilt > 10
    # cos(倾角) 正好在 0.1 两侧：一侧外推，一侧不外推
    hole = (np.eye(3), np.zeros(3))
    for cos_t, extrapolated in ((0.11, True), (0.09, False)):
        tube = (rotvec_to_matrix([np.arccos(cos_t), 0, 0]), np.array([0.0, 0.0, 0.01]))
        lat, depth, tilt, mouth = tip_errors(hole, tube)
        assert (mouth != lat) == extrapolated
    return worst, big_tilt


def test_tube_axis_opposite_to_hole_axis():
    """管轴和孔轴正好反向（差 180 度）：转轴定不下来，任取一根垂直于管轴的；速度是有限的，角速度大小 = 增益 × π。"""
    tube = TUBE_IN_CAM
    a_h = -tube[0][:, 2]
    goal = tube[1] + np.array([0.01, 0.0, 0.0])
    v = tip_servo_twist(goal, a_h, tube, 0.5)
    assert np.all(np.isfinite(v))
    assert abs(np.linalg.norm(v[3:]) - 0.5 * np.pi) < 1e-9 and abs(v[3:] @ tube[0][:, 2]) < 1e-9
    tip_vel = v[:3] + np.cross(v[3:], tube[1])
    assert np.abs(tip_vel - 0.5 * (goal - tube[1])).max() < 1e-9, "管尖仍然朝目标点走"
    # 差一点点不到 180 度：走的是普通分支，结果连续（角速度大小几乎一样）
    a_near = rotvec_to_matrix([1e-6, 0, 0]) @ a_h
    v2 = tip_servo_twist(goal, a_near, tube, 0.5)
    assert abs(np.linalg.norm(v2[3:]) - 0.5 * np.pi) < 1e-5
    return np.linalg.norm(v[3:])


def test_jam_min_travel_threshold():
    """下插速度压到 1 毫米/秒：0.5 秒里指令只想走 0.5 毫米，不到 jam_min_travel（1 毫米），顶住了也不判 jammed。
    关掉 no_progress（jam_net_time=None）时只能等下插超时（这是加 no_progress 之前的行为和断言）；
    默认参数下现在由 no_progress 在顶住 1.4 秒左右退回；把 jam_min_travel 调到 0.2 毫米则 jammed 先判。"""
    slow = dict(insert_speed=0.001, insert_timeout=30.0)
    log, out = run(TubeInsertController(InsertParams(jam_net_time=None, **slow)), RACK, block_depth=-0.015)
    assert out.status == "failed" and out.reason == "timeout_insert"
    blocked_for = sum(log["blocked"]) * DT
    log1, out1 = run(TubeInsertController(InsertParams(**slow)), RACK, block_depth=-0.015)
    assert out1.status == "failed" and out1.reason == "no_progress" and out1.retreated
    t1 = (log1["phase"].index("retreat") - log1["blocked"].index(True)) * DT
    assert 1.2 <= t1 < 1.8      # 2 秒窗口里指令 2 毫米，净下降不到它的三成（0.6 毫米）时触发：顶住约 1.4 秒
    log2, out2 = run(TubeInsertController(InsertParams(jam_min_travel=0.0002, **slow)), RACK, block_depth=-0.015)
    assert out2.reason == "jammed" and out2.retreated
    t2 = (log2["phase"].index("retreat") - log2["blocked"].index(True)) * DT
    return blocked_for, t2, t1


# ---------- 10. 输入检查 ----------
def test_bad_input_raises():
    q = taught_q()
    good = dict(tag_in_cam=RACK.tag_in_cam(q), hole_in_tag=HOLE_IN_TAG, tube_in_cam=TUBE_IN_CAM,
                jacobian=camera_jacobian(q), q=q, q_min=-Q_MAX, q_max=Q_MAX, qd_max=1.0, dt=DT)
    bad = [dict(tag_in_cam=(np.eye(3),)), dict(tag_in_cam=(np.eye(2), np.zeros(3))),
           dict(tag_in_cam=(np.eye(3), np.array([0, 0, np.nan]))), dict(hole_in_tag=None),
           dict(tube_in_cam=(np.eye(3), np.zeros(2))), dict(jacobian=np.zeros((5, N))), dict(q=q[:6]),
           dict(dt=-1.0), dict(contact_force=np.zeros(2)), dict(contact_force=np.array([0, np.inf, 0]))]
    for change in bad:
        args = dict(good)
        args.update(change)
        try:
            TubeInsertController().step(**args)
        except ValueError:
            continue
        raise AssertionError(f"应当报错：{list(change)}")
    return len(bad)


# ---------- 11. 仿真场景的尺寸和参数，加噪声 ----------
def noise_sweep(params, measure_factory, seeds=10, rack=RACK):
    """同一组参数、同一种噪声，换 seeds 组随机数各跑一次。"""
    outcomes, t_insert, top, mid, tilt_max, paused = {}, [], [], [], [], []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        measure = measure_factory(rng)
        log, out = run(TubeInsertController(params), rack, measure=lambda tag, k: measure(tag))
        key = "done" if out.status == "done" else out.reason
        outcomes[key] = outcomes.get(key, 0) + 1
        top.append(min(log["margin_top"]))
        mid.append(min(log["margin_mid"]))
        if "insert" in log["phase"]:
            t_insert.append(log["phase"].index("insert") * DT)
            ins = [k for k, ph in enumerate(log["phase"]) if ph == "insert"]
            tilt_max.append(max(log["tilt"][k] for k in ins))
            paused.append(sum(1 for k in ins if not log["descending"][k]) * DT)
    return dict(outcomes=outcomes, t_insert=np.mean(t_insert) if t_insert else np.nan,
                margin_top=min(top), margin_mid=min(mid), tilt_max=max(tilt_max) if tilt_max else np.nan,
                paused=np.mean(paused) if paused else np.nan)


def single_frame_noise(noise_px, n=2000):
    """管尖在对准位置时，单帧测量算出来的横向偏差、倾角、深度抖多少。"""
    log, _ = run(TubeInsertController(scene_params()), RACK)
    q = log["q"][log["phase"].index("insert")]
    rng = np.random.default_rng(0)
    vals = np.array([independent_errors(compose_hole(measure_pixel(RACK.tag_in_cam(q), noise_px, rng)), TUBE_IN_CAM)[:3]
                     for _ in range(n)])
    return np.sqrt(np.mean(vals[:, 0] ** 2)), np.sqrt(np.mean(vals[:, 2] ** 2)), np.std(vals[:, 1])


def test_scene_without_noise():
    """仿真场景的参数（插深 60 毫米），没有噪声：四个角都插到位，顶板和隔板处都没碰。"""
    rows = []
    for rack in CORNERS + [Rack(0.03, -0.03, 10 * DEG, 2 * DEG, -2 * DEG)]:
        log, out = run(TubeInsertController(scene_params()), rack)
        assert out.status == "done", out.reason
        assert abs(log["depth"][-1] - 0.060) < 0.0005 + 1e-5 and log["lateral"][-1] < 1e-4
        top, mid = min(log["margin_top"]), min(log["margin_mid"])
        assert top > 0.9e-3 and mid > 0.9e-3 and all(log["in_view"])
        rows.append((out.t_total, log["phase"].index("insert") * DT, top, mid, log["depth"][-1]))
    return rows


def test_scene_with_noise():
    """仿真场景的参数加噪声。断言：真的下插了的那些次里，管壁没有嵌进孔壁（余量 > 0）；
    0.1 像素噪声时 10 次都插到位；1 度倾角噪声时没有因为门槛过不了而超时。其余成功率只打印。"""
    rows = []
    cases = [("像素噪声 %.1f" % px, (lambda px: lambda rng: lambda tag: measure_pixel(tag, px, rng))(px))
             for px in (0.1, 0.2, 0.3, 0.5)]
    cases += [("倾角噪声 %.1f 度" % d,
               (lambda d: lambda rng: lambda tag: measure_direct(tag, rng, pos=0.0002, tilt=d * DEG, yaw=0.1 * DEG))(d))
              for d in (0.5, 1.0, 2.0)]
    variants = [("仿真实际用的", scene_params()),
                ("门槛放宽到暂停 0.7、退回 1.0 毫米", scene_params(insert_lat_abort=0.001, insert_lat_pause=0.0007)),
                ("不滤波（filter_alpha=1）", scene_params(filter_alpha=1.0))]
    for vname, params in variants:
        for cname, factory in cases:
            r = noise_sweep(params, factory)
            assert r["margin_top"] > 0 and r["margin_mid"] > 0, f"{vname} {cname}：管壁嵌进孔壁了"
            rows.append((vname, cname, r))
    by = {(v, c): r for v, c, r in rows}
    assert by[("仿真实际用的", "像素噪声 0.1")]["outcomes"] == {"done": 10}
    assert by[("仿真实际用的", "倾角噪声 1.0 度")]["outcomes"].get("timeout_align", 0) == 0, \
        "1 度倾角噪声下连续 10 帧的门槛应当能过"
    return rows


if __name__ == "__main__":
    e, t = test_tip_twist_matches_finite_difference()
    print(f"[1] 管尖速度指令与差分的最大偏差：位置变化率 {e:.1e}，倾角变化率 {t:.1e}")
    print("[1] 只靠关节角推算码的位姿，机械臂乱走 5 秒后的漂移：")
    for speed, moved, pos, ang in test_dead_reckoning_accuracy():
        print(f"      关节速度量级 {speed:.2f} 弧度/秒，相机走了 {moved * 100:.1f} 厘米：位置差 {pos * 1000:.4f} 毫米，"
              f"姿态差 {ang:.5f} 度")

    print("[2] 正常收敛（默认参数，插深 30 毫米）：")
    for T, lat0, tilt0, lat, depth, tilt, margin in test_normal_insertion():
        print(f"      起点横向 {lat0 * 1000:5.1f} 毫米、倾角 {tilt0 / DEG:4.2f} 度 -> {T:5.2f} 秒插到位："
              f"横向 {lat * 1000:.4f} 毫米，深度 {depth * 1000:.2f} 毫米，倾角 {tilt / DEG:.4f} 度；"
              f"途中管壁离顶板孔壁最少 {margin * 1000:.3f} 毫米")

    d, shake_d, shake_T, hold, small = test_no_descent_before_gate()
    print(f"[3] 下插之前管尖最低到过孔口上方 {-d * 1000:.2f} 毫米（对准高度 20 毫米）；进入下插前 10 帧都看到码且在门槛内")
    print(f"[3] 架子一直晃（±5 毫米、1 赫兹）：{shake_T:.2f} 秒后 timeout_align，最多连续满足 {hold} 帧，管尖最低到孔口上方 "
          f"{-shake_d * 1000:.2f} 毫米，没有下插")
    if small is None:
        print("[3] 已知局限：架子小幅晃（±2 毫米、1 赫兹）这次没有进入下插")
    else:
        print(f"[3] 已知局限：架子小幅晃（±2 毫米、1 赫兹）时门槛被估计值骗过，进入下插那一帧真实横向偏差 "
              f"{small[2] * 1000:.2f} 毫米，结果 {small[0]} {small[1]}，途中顶板处余量最小 {small[3] * 1000:.2f} 毫米"
              f"（负数 = 真机上已经碰到孔壁；假世界没有碰撞，所以没触发接触保护）")
    lift_T, drift = test_lift_before_lateral_move()
    print(f"[3] 起点太低：先抬高 {lift_T:.2f} 秒，这期间横向只变了 {drift * 1000:.3f} 毫米，然后才横移，最后插到位")

    r = test_tag_lost()
    print(f"[4] 一直没看到码：{r['never']:.2f} 秒后 tag_lost，没动过")
    print(f"[4] 粗对准途中丢 0.3 秒：继续走（关节动了 {r['short'][1]:.3f} 弧度），最后横向 {r['short'][0] * 1000:.4f} 毫米，插到位")
    print(f"[4] 粗对准途中丢了没回来：{r['approach']:.2f} 秒时 tag_lost 停下")
    print(f"[4] 对准位置看不到码：tag_lost，管尖最低到孔口上方 {-r['hover'] * 1000:.1f} 毫米，没有下插")
    b = r["blind"]
    print(f"[4] 下插全程看不到码（盲插 {b[0]:.2f} 秒）：插到位，真实横向 {b[1] * 1000:.4f} 毫米，深度 {b[2] * 1000:.2f} 毫米，"
          f"途中余量最少 {b[3] * 1000:.3f} 毫米")
    print(f"[4] 只允许盲插 1 秒：管尖降到孔口上方 {-r['blind_limit'][0] * 1000:.1f} 毫米时 tag_lost，退回到孔口上方 "
          f"{-r['blind_limit'][1] * 1000:.1f} 毫米")
    print(f"[4] 码每 3 帧丢 1 帧：{r['flicker']:.2f} 秒插到位")

    r = test_rack_pushed_during_insertion()
    print(f"[5] 下插途中架子被推 8 毫米：看得到码时 measurement_jump 退回，管尖最低到孔口上方 {-r['jump_seen'] * 1000:.1f} 毫米；"
          f"盲插 0.5 秒后才看到时最低到 {-r['jump_blind'] * 1000:.1f} 毫米")
    print(f"[5] 被推 2 毫米：暂停下降 {r['small'][0]:.2f} 秒修正后继续，进孔以后真实横向最大 {r['small'][1] * 1000:.3f} 毫米，插到位")

    r = test_timeouts()
    print(f"[6] 超时：粗对准 {r['approach']:.2f} 秒停下；精对准 {r['align']:.2f} 秒停下；下插超时时深 "
          f"{r['insert'][0] * 1000:.1f} 毫米，退回到孔口上方 {-r['insert'][1] * 1000:.1f} 毫米；"
          f"退回也超时（只给 0.2 秒）就停在深 {r['retreat'] * 1000:.1f} 毫米处（retreated=False）")

    peak, scale, T = test_joint_speed_limit_closed_loop()
    print(f"[7] 关节限速 0.005 弧度/秒：全程最大指令 {peak:.4f}，最小缩放 {scale:.3f}，{T:.1f} 秒插到位")
    travel, closest, T, lat = test_joint_limit_closed_loop()
    print(f"[7] 关节限位挡在路上（不设限位时这个关节要转 {travel:.3f} 弧度，限位设在 0.08 处）：离限位最近 {closest:.4f} 弧度，"
          f"{T:.2f} 秒时 joint_limit 停下，这时横向还差 {lat * 1000:.1f} 毫米")
    (T1, p1, s1), (T2, p2, sat) = test_near_singular_closed_loop()
    print(f"[7] 接近奇异（架子够不着）：有阻尼 {T1:.2f} 秒时 singular 停下，最大关节速度 {p1:.3f} 弧度/秒，最小奇异值 {s1:.4f}；"
          f"关掉阻尼则 {T2:.0f} 秒 timeout_approach，最大关节速度 {p2:.3f}，{sat * 100:.0f}% 的帧顶在上限")

    r = test_contact_force()
    print(f"[8] 接触力 8 牛（门槛 5 牛）：顶住后 {r['insert'][0]:.2f} 秒转入退回，最深 {r['insert'][1] * 1000:.2f} 毫米，"
          f"退到孔口上方 {-r['insert'][2] * 1000:.1f} 毫米；3 牛时默认由 contact_sustained 拦住，关掉小力检查则由 jammed 兜底；单帧 20 牛尖峰不触发")
    print(f"[8] 粗对准途中碰到东西：{r['approach']:.2f} 秒时 contact_force 原地停下；"
          f"退回时被拽住：退了 {r['stuck'][1]:.2f} 秒后停在深 {r['stuck'][0] * 1000:.1f} 毫米处（retreated=False）")
    r = test_jam_without_force_signal()
    print(f"[8] 没有力信号、顶在孔沿上：{r['rim'][0]:.2f} 秒后 jammed 退回（这期间指令想再下 {r['rim'][1] * 1000:.1f} 毫米），"
          f"最深 {r['rim'][2] * 1000:.2f} 毫米；深 15 毫米处卡住同样退回")
    print(f"[8] 不误判：跟踪滞后 0.1 / 0.3 秒都插到位（深度 {r['lag0.1'][0] * 1000:.2f} / {r['lag0.3'][0] * 1000:.2f} 毫米）；"
          f"雅可比人为捏成接近奇异、连续 100 帧阻尼减速也没有判 jammed")

    mouth, top, mid, table = test_lateral_at_mouth()
    print(f"[9] 管尖在孔轴上、深 60 毫米、歪 1 度：管尖处偏差 0，孔口处偏差 {mouth * 1000:.3f} 毫米，"
          f"顶板处余量 {top * 1000:.3f} 毫米，隔板处 {mid * 1000:.3f} 毫米")
    print("[9] 深 60 毫米时的余量（径向间隙 1 毫米；倾角取让孔口处偏得更多的方向；负数 = 已经碰到）：")
    print("      管尖处偏差  倾角    孔口处偏差   顶板处余量   隔板处余量")
    for lat_mm, tilt_deg, m, a, b in table:
        print(f"      {lat_mm:4.1f} 毫米   {tilt_deg:3.1f} 度   {m * 1000:5.2f} 毫米   {a * 1000:6.2f} 毫米   {b * 1000:6.2f} 毫米")

    w, n = test_tip_errors_against_independent_formula()
    print(f"[9] tip_errors 和独立另写的算法在 400 组随机位姿上最大相差 {w:.1e}；其中 {n} 组倾角大到 cos ≤ 0.1，孔口处偏差不外推")
    print(f"[9] 管轴和孔轴正好反向：速度有限，角速度 {test_tube_axis_opposite_to_hole_axis():.4f} 弧度/秒（= 增益 0.5 × π）")
    blocked_for, t2, t1 = test_jam_min_travel_threshold()
    print(f"[9] 下插速度 1 毫米/秒时顶住：默认参数 {t1:.2f} 秒后 no_progress 退回")
    print(f"[9] 同上但关掉 no_progress：指令下降量不到 jam_min_travel，顶了 {blocked_for:.1f} 秒到 timeout_insert；"
          f"jam_min_travel 调到 0.2 毫米则 {t2:.2f} 秒后 jammed")
    print(f"[10] 输入检查：{test_bad_input_raises()} 种错误输入都报 ValueError")

    print("[11] 仿真场景参数（插深 60 毫米，精对准 0.5 毫米 / 0.5 度，暂停 0.6、退回 0.8 毫米），没有噪声：")
    for T, t_ins, top, mid, depth in test_scene_without_noise():
        print(f"      {T:5.2f} 秒插到 {depth * 1000:.2f} 毫米，第 {t_ins:.2f} 秒开始下插，余量最少：顶板 {top * 1000:.3f}、隔板 {mid * 1000:.3f} 毫米")
    print("[11] 码边长 36 毫米、相机离码约 19 厘米时，单帧测量（4 个角加像素噪声再单应分解）在对准位置的抖动：")
    for px in (0.1, 0.2, 0.3, 0.5):
        lat, tilt, depth = single_frame_noise(px)
        print(f"      {px:.1f} 像素：横向 {lat * 1000:.2f} 毫米，倾角 {tilt / DEG:.2f} 度（均方根），深度 {depth * 1000:.2f} 毫米（标准差）")
    print("[11] 加噪声，每格 10 组随机数（架子偏 3 厘米、-3 厘米、10 度）：")
    last = None
    for vname, cname, r in test_scene_with_noise():
        if vname != last:
            print(f"    参数：{vname}")
            last = vname
        res = "，".join(f"{k} {v}" for k, v in sorted(r["outcomes"].items()))
        if np.isnan(r["t_insert"]):
            print(f"      {cname}：{res}；没有一次进入下插")
            continue
        print(f"      {cname}：{res}；开始下插平均 {r['t_insert']:.1f} 秒；最差余量 顶板 {r['margin_top'] * 1000:.2f}、"
              f"隔板 {r['margin_mid'] * 1000:.2f} 毫米；下插中真实倾角最大 {r['tilt_max'] / DEG:.2f} 度；平均暂停 {r['paused']:.1f} 秒")
    print("tube_insert 核对通过")
