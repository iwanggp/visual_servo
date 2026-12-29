"""图像延迟（传 q_now 补偿）和“断断续续地卡住”的核对。

假世界（tube_insert_testbed.py），没有碰撞；“卡住”“被孔沿推开”都是人为设定的，见各测试的说明。
真值都用测试台里独立写的 world_errors（世界系，不调用被测代码）。
参数用仿真实际用的那组（插深 60 毫米，暂停 0.6、退回 0.8 毫米）。

延迟的模拟：每帧把（码位姿真值, 关节角）存进队列，传给 step 的码位姿、q、雅可比都是 delay 帧之前的
（三者配对），指令当帧生效。pass_now=True 时另外把这一刻的实际关节角作为 q_now 传进去。
"""
import numpy as np

from tube_insert import InsertParams, TubeInsertController
from tube_insert_testbed import (DT, HOLE_IN_TAG, N, Q_MAX, Q_MIN, QD_MAX, TUBE_IN_CAM, Rack, camera_jacobian,
                                 taught_q, wall_margin, world_errors)

DEG = np.pi / 180
RACK = Rack(0.03, -0.03, 10 * DEG)
TARGET = 0.060


def params(**kw):
    d = dict(insert_depth=TARGET, hover_height=0.02, align_lat_tol=0.0005, align_tilt_tol=0.5 * DEG,
             insert_lat_pause=0.0006, insert_lat_abort=0.0008, insert_blind_time_max=10.0)
    d.update(kw)
    return InsertParams(**d)


def run_loop(delay=0, pass_now=True, jacobian_from="image", lag=None, visible=None, block_depth=None,
             block_mode="freeze", rack_at=None, p=None, steps=4000, q_max=Q_MAX, qd_max=QD_MAX):
    """闭环。delay 可以不是整数（按相邻两帧的关节角线性插值，码位姿用插值出来的关节角处的真值）。

    block_depth：真实深度到这个值以后再往下就被挡住。block_mode：
      "freeze" 机械臂这一步不动；
      "slide"  不往下走，而是被孔沿往旁边推（管尖以 3 毫米/秒横移），模拟圆底顶在孔沿上被推开。
      "rim"    照仿真记录（testdata_jam_real.json）里“顶一下、暂停、被顶回来”的样子设定：
               发下降指令的帧只走指令的六成，同时被往旁边推（3 毫米/秒）；
               暂停的帧里管尖以 0.4 毫米/秒被顶回来（最多退回 0.5 毫米），横向修正只生效两成。
      "hold"   照记录里“碰到以后一直暂停”的样子设定：发下降指令的帧同 "rim"；一旦暂停，机械臂就不动了
               （横向修不回来，估计值停在暂停门槛和退回门槛之间）。
    """
    ctrl = TubeInsertController(p if p is not None else params())
    q = taught_q()
    qd_act = np.zeros(N)
    q_hist = []
    log = {k: [] for k in ("phase", "reason", "lateral", "depth", "tilt", "est_depth", "est_lateral", "margin_top",
                           "margin_mid", "descending", "blocked", "qd", "q")}
    out, blocked = None, False
    for k in range(steps):
        rack = RACK if rack_at is None else rack_at(k, log)
        q_hist.append(q.copy())
        idx = max(0.0, len(q_hist) - 1 - delay)
        lo = int(np.floor(idx))
        hi = min(lo + 1, len(q_hist) - 1)
        q_img = q_hist[lo] + (q_hist[hi] - q_hist[lo]) * (idx - lo)
        seen = True if visible is None else visible(k, log)
        tag = rack.tag_in_cam(q_img) if seen else None
        J = camera_jacobian(q_img if jacobian_from == "image" else q)
        kw = dict(q_now=q) if pass_now else {}
        out = ctrl.step(tag, HOLE_IN_TAG, TUBE_IN_CAM, J, q_img, Q_MIN, q_max, qd_max, DT, **kw)
        lat, depth, tilt, _ = world_errors(rack, q)
        top, mid = wall_margin(rack.hole_in_cam(q), TUBE_IN_CAM)
        for key, val in (("phase", out.phase), ("reason", out.reason), ("lateral", lat), ("depth", depth),
                         ("tilt", tilt), ("est_depth", out.depth), ("est_lateral", out.lateral),
                         ("margin_top", top), ("margin_mid", mid), ("descending", out.descending),
                         ("blocked", blocked), ("qd", out.qd.copy()), ("q", q.copy())):
            log[key].append(val)
        if out.status != "running":
            break
        qd_act = out.qd if lag is None else qd_act + (out.qd - qd_act) * (1 - np.exp(-DT / lag))
        q_new = q + qd_act * DT
        blocked = False
        if block_depth is not None and block_mode in ("rim", "hold"):
            d_new = world_errors(rack, q_new)[1]
            a_cam = rack.hole_in_cam(q)[0][:, 2]
            J_pinv = np.linalg.pinv(camera_jacobian(q))
            if out.descending and d_new > block_depth:
                blocked = True
                twist = np.r_[np.array([0.003, 0, 0]) + a_cam * 0.6 * max(d_new - depth, 0.0) / DT, 0, 0, 0]
                q_new = q + J_pinv @ twist * DT
            elif not out.descending and out.phase == "insert" and depth > block_depth - 0.0005:
                blocked = True
                if block_mode == "hold":
                    q_new = q
                else:
                    q_new = q + 0.2 * qd_act * DT + J_pinv @ np.r_[-a_cam * 0.0004, 0, 0, 0] * DT
        elif block_depth is not None:
            d_new = world_errors(rack, q_new)[1]
            if d_new > block_depth and d_new > depth:
                blocked = True
                qd_act = np.zeros(N)
                q_new = q
                if block_mode == "slide":
                    # 被孔沿推开：管尖沿相机系 X 方向横移，不转动、不下降
                    twist = np.array([0.003, 0, 0, 0, 0, 0])
                    q_new = q + np.linalg.pinv(camera_jacobian(q)) @ twist * DT
        q = q_new
    return log, out


def summary(log, out):
    ins = [k for k, ph in enumerate(log["phase"]) if ph == "insert"]
    est_err = max((abs(log["est_depth"][k] - log["depth"][k]) for k in ins), default=np.nan)
    return dict(status=out.status, reason=out.reason, retreated=out.retreated, t=out.t_total,
                final_depth=log["depth"][-1], max_depth=max(log["depth"]), final_lateral=log["lateral"][-1],
                top=min(log["margin_top"]), mid=min(log["margin_mid"]), est_depth_err=est_err,
                lat_max_in_hole=max((l for l, d in zip(log["lateral"], log["depth"]) if d > 0), default=0.0),
                t_insert=len(ins) * DT)


def ok(s, depth_over=0.0005):
    """合格：报 done，真实深度离目标不超过 0.5 毫米（两边），余量 > 0.9 毫米，最后横向 < 0.1 毫米。"""
    return (s["status"] == "done" and abs(s["final_depth"] - TARGET) <= 0.0005 + 1e-5
            and s["max_depth"] <= TARGET + depth_over and s["top"] > 0.9e-3 and s["mid"] > 0.9e-3
            and s["final_lateral"] < 1e-4)


# ---------- 1. 传了 q_now ----------
def test_delay_with_q_now():
    """延迟 0 ~ 20 帧，传 q_now：都合格（到位深度、余量），没有 jammed；控制器估的当前深度和真值差不到 0.1 毫米。"""
    rows = []
    for delay in (0, 1.5, 2, 5, 10, 15, 20):
        s = summary(*run_loop(delay, pass_now=True))
        rows.append((delay, s))
        assert ok(s), f"延迟 {delay} 帧（传 q_now）不合格：{s}"
        assert s["reason"] == "" and s["est_depth_err"] < 1e-4
    return rows


def test_q_now_equal_to_q_changes_nothing():
    """没有延迟时传 q_now = q 和不传，每一帧的关节速度指令一样。"""
    a, _ = run_loop(0, pass_now=True)
    b, _ = run_loop(0, pass_now=False)
    assert len(a["qd"]) == len(b["qd"])
    diff = np.abs(np.array(a["qd"]) - np.array(b["qd"])).max()
    assert diff < 1e-12
    return diff, len(a["qd"])


# ---------- 2. 没传 q_now（原来的行为，留作记录） ----------
def test_delay_without_q_now_legacy():
    """不传 q_now 时延迟没有补偿：到深度的判断用的是旧画面，延迟越大插得越过头；延迟 20 帧时误报 jammed。
    这几条断言记录的是**不传 q_now 时的行为**（不是想要的），和审查报告里的表一致。"""
    rows = []
    for delay in (0, 2, 5, 10, 15, 20):
        s = summary(*run_loop(delay, pass_now=False))
        rows.append((delay, s))
    by = dict(rows)
    assert ok(by[0]) and ok(by[2])
    assert by[10]["status"] == "done" and by[10]["max_depth"] > TARGET + 0.0008      # 插过头约 1 毫米
    assert by[15]["status"] == "done" and by[15]["max_depth"] > TARGET + 0.0018      # 插过头约 2 毫米，仍报 done
    assert by[20]["reason"] == "jammed" and by[20]["max_depth"] < 0                  # 没卡住却报 jammed
    return rows


# ---------- 3. 真的卡住时仍要触发 ----------
def test_real_jam_still_detected_with_delay():
    rows = []
    for delay in (0, 5, 20):
        log, out = run_loop(delay, pass_now=True, block_depth=0.010)
        s = summary(log, out)
        t = (log["phase"].index("retreat") - log["blocked"].index(True)) * DT
        rows.append((delay, t, s))
        assert s["status"] == "failed" and s["reason"] == "jammed" and s["retreated"], f"延迟 {delay}：{s}"
        assert t < 0.6 and s["max_depth"] < 0.0105
    return rows


# ---------- 4. 延迟 + 丢码盲插 ----------
def test_delay_with_blind_insertion():
    """进入下插以后一直看不到码，靠推算盲插，同时有延迟。"""
    rows = []
    blind = lambda k, log: not log["phase"] or log["phase"][-1] != "insert"
    for delay in (0, 2, 10, 20):
        s = summary(*run_loop(delay, pass_now=True, visible=blind))
        rows.append((delay, s))
        assert ok(s), f"延迟 {delay} 帧盲插不合格：{s}"
    return rows


# ---------- 5. 延迟 + 机械臂跟踪滞后 ----------
def test_delay_with_tracking_lag():
    """机械臂跟踪速度指令有一阶滞后（0.1、0.3 秒）。滞后本身会让机械臂在指令归零后再滑一点，
    不能误报 jammed；深度离目标不超过 1 毫米；余量 > 0.8 毫米（滞后 0.3 秒加延迟 20 帧时横向会有 0.13 毫米的稳态偏差，
    来自雅可比是拍图时刻的，见第 6 组）。"""
    rows = []
    for lag in (0.1, 0.3):
        for delay in (2, 10, 20):
            s = summary(*run_loop(delay, pass_now=True, lag=lag))
            rows.append((lag, delay, s))
            assert s["status"] == "done" and s["reason"] == "", f"滞后 {lag} 延迟 {delay}：{s}"
            assert abs(s["final_depth"] - TARGET) < 0.001 and s["top"] > 0.8e-3 and s["mid"] > 0.8e-3
    return rows


# ---------- 6. 雅可比对应哪个时刻 ----------
def test_jacobian_time():
    """传 q_now 时，jacobian 用拍图时刻的关节角算（约定）还是用当前关节角算：两种都跑一遍。
    盲插时差别才显出来（盲插全靠关节角之差乘雅可比推算）。"""
    blind = lambda k, log: not log["phase"] or log["phase"][-1] != "insert"
    rows = []
    for delay in (2, 20):
        for jf in ("image", "now"):
            for name, vis in (("看得到码", None), ("盲插", blind)):
                s = summary(*run_loop(delay, pass_now=True, jacobian_from=jf, visible=vis))
                rows.append((delay, jf, name, s))
                if jf == "image":
                    assert ok(s)
    return rows


# ---------- 7. 限位用当前关节角 ----------
def test_limits_use_q_now():
    """q（拍图时）离限位还远，q_now 已经到了限位前的留量处：朝限位方向不再走。"""
    q_img = taught_q()
    J = camera_jacobian(q_img)
    tag = Rack().shifted([0.0, 0.0, -0.03]).tag_in_cam(q_img)          # 架子低 3 厘米：要往下走
    ref = TubeInsertController(params()).step(tag, HOLE_IN_TAG, TUBE_IN_CAM, J, q_img, Q_MIN, Q_MAX, QD_MAX, DT)
    j = int(np.argmax(np.abs(ref.qd)))
    sign = np.sign(ref.qd[j])
    q_now = q_img.copy()
    q_now[j] += sign * 0.01
    q_min, q_max = Q_MIN.copy(), Q_MAX.copy()
    if sign > 0:
        q_max[j] = q_now[j] + 0.02          # q_now 正好在留量（0.02 弧度）边上；q_img 离留量还有 0.01
    else:
        q_min[j] = q_now[j] - 0.02
    old = TubeInsertController(params()).step(tag, HOLE_IN_TAG, TUBE_IN_CAM, J, q_img, q_min, q_max, QD_MAX, DT)
    new = TubeInsertController(params()).step(tag, HOLE_IN_TAG, TUBE_IN_CAM, J, q_img, q_min, q_max, QD_MAX, DT,
                                              q_now=q_now)
    assert abs(old.qd[j]) > 1e-3, "不传 q_now：按旧关节角以为还有余地，还在朝限位走"
    assert np.abs(new.qd).max() < 1e-12 and new.joint.limiting_kind == "position" and new.joint.limiting_joint == j
    # 输入检查
    for bad in (q_now[:6], np.full(N, np.nan)):
        try:
            TubeInsertController(params()).step(tag, HOLE_IN_TAG, TUBE_IN_CAM, J, q_img, Q_MIN, Q_MAX, QD_MAX, DT,
                                                q_now=bad)
        except ValueError:
            continue
        raise AssertionError("q_now 形状不对或含非有限数应当报错")
    return abs(old.qd[j]), j


# ---------- 8. 断断续续地卡住（没有力信号） ----------
def test_stop_and_go_jam_without_force():
    """没有力信号。管尖到深 4.5 毫米处被孔沿挡住并被往旁边推（人为设定，模仿审查看到的情况）：
    估的横向偏差超过暂停门槛 -> 暂停、修正 -> 再往下 -> 又被推开，如此反复，每次往下的时间都不到 0.5 秒。
    卡住判断把各段下降的帧累计起来看，几轮之后判 jammed 退回，不用等 15 秒的下插超时。"""
    log, out = run_loop(0, pass_now=False, block_depth=0.0045, block_mode="slide")
    s = summary(log, out)
    first = log["blocked"].index(True)
    stop = log["phase"].index("retreat") if "retreat" in log["phase"] else len(log["phase"])
    ins = [k for k in range(first, stop)]
    pauses = sum(1 for a, b in zip(ins, ins[1:]) if log["descending"][a] and not log["descending"][b])
    longest = 0
    n = 0
    for k in ins:
        n = n + 1 if log["descending"][k] else 0
        longest = max(longest, n)
    assert out.status == "failed" and out.reason == "jammed" and out.retreated, s
    assert (stop - first) * DT < 8.0 and s["max_depth"] < 0.0046
    assert pauses >= 2 and longest * DT < 0.5, "这个情形应当确实是断断续续的（每段下降不到 0.5 秒）"
    return (stop - first) * DT, pauses, longest * DT, s


def test_repeated_pauses_without_jam_are_fine():
    """下插途中架子每隔 3 秒被碰一下（每次 2 毫米，来回），每次都暂停、修正、再继续，但没有东西挡着：
    不能判 jammed，照样插到位。为了让 2 毫米的偏差只引起暂停而不是退回，这一条把退回门槛放到 3 毫米
    下插超时放到 40 秒（假世界没有碰撞，这里只看卡住判断会不会被反复暂停骗到）。"""
    def rack_at(k, log):
        if not log["phase"] or log["phase"][-1] != "insert":
            return RACK
        n = sum(1 for ph in log["phase"] if ph == "insert") // 150
        return RACK.shifted([0.002 * (n % 2), 0, 0])
    log, out = run_loop(0, pass_now=False, rack_at=rack_at, p=params(insert_lat_abort=0.003, insert_timeout=40.0))
    s = summary(log, out)
    ins = [k for k, ph in enumerate(log["phase"]) if ph == "insert"]
    pauses = sum(1 for a, b in zip(ins, ins[1:]) if log["descending"][a] and not log["descending"][b])
    assert out.status == "done" and out.reason == "" and pauses >= 3, (s, pauses)
    return pauses, s


# ---------- 9. 能接受的最大延迟 ----------
def max_delay(pass_now, candidates):
    last_ok, first_bad = None, None
    for d in candidates:
        s = summary(*run_loop(d, pass_now=pass_now))
        if ok(s):
            last_ok = d
        else:
            first_bad = (d, s)
            break
    return last_ok, first_bad


def test_max_delay():
    with_now = max_delay(True, (20, 30, 40, 50, 75, 100))
    without = max_delay(False, (0, 1, 2, 3, 4, 5, 6, 8, 10))
    assert with_now[0] is not None and with_now[0] >= 20
    assert without[0] is not None and without[0] >= 2
    return with_now, without


def describe(s):
    return (f"{s['status']} {s['reason'] or '-':<8} 用时 {s['t']:5.2f} 秒，最终深度 {s['final_depth'] * 1000:6.2f}、最深 "
            f"{s['max_depth'] * 1000:6.2f} 毫米，最后横向 {s['final_lateral'] * 1000:.4f} 毫米，余量 顶板 {s['top'] * 1000:.2f}、"
            f"隔板 {s['mid'] * 1000:.2f} 毫米")


if __name__ == "__main__":
    import sys
    legacy_only = "--legacy" in sys.argv
    if not legacy_only:
        print("[1] 传 q_now（合格 = done、深度离 60 毫米不超过 0.5、余量 > 0.9、最后横向 < 0.1 毫米）：")
        for delay, s in test_delay_with_q_now():
            print(f"    延迟 {delay:4} 帧：{describe(s)}；下插中估的当前深度和真值最多差 {s['est_depth_err'] * 1000:.4f} 毫米")
        diff, n = test_q_now_equal_to_q_changes_nothing()
        print(f"[1] 延迟 0 时传 q_now = q 和不传：{n} 帧的关节速度指令最大相差 {diff:.1e}")
    print("[2] 不传 q_now（原来的行为，没有补偿）：")
    for delay, s in (test_delay_without_q_now_legacy() if not legacy_only else
                     [(d, summary(*run_loop(d, pass_now=False))) for d in (0, 2, 5, 10, 15, 20)]):
        print(f"    延迟 {delay:4} 帧：{describe(s)}")
    if legacy_only:
        for mode in ("slide",):
            log, out = run_loop(0, pass_now=False, block_depth=0.0045, block_mode=mode)
            print("    断断续续卡住：", describe(summary(log, out)), "下插阶段", sum(1 for p in log["phase"] if p == "insert") * DT, "秒")
        sys.exit(0)
    print("[3] 真的卡住（深 10 毫米处挡住，没有力信号），传 q_now：")
    for delay, t, s in test_real_jam_still_detected_with_delay():
        print(f"    延迟 {delay:2} 帧：挡住后 {t:.2f} 秒 {s['reason']}，退回 {s['retreated']}，最深 {s['max_depth'] * 1000:.2f} 毫米")
    print("[4] 延迟 + 进入下插后一直看不到码（盲插），传 q_now：")
    for delay, s in test_delay_with_blind_insertion():
        print(f"    延迟 {delay:2} 帧：{describe(s)}；进孔后真实横向最大 {s['lat_max_in_hole'] * 1000:.3f} 毫米")
    print("[5] 延迟 + 机械臂跟踪滞后，传 q_now：")
    for lag, delay, s in test_delay_with_tracking_lag():
        print(f"    滞后 {lag} 秒、延迟 {delay:2} 帧：{describe(s)}")
    print("[6] 传 q_now 时 jacobian 用哪个时刻的关节角算：")
    for delay, jf, name, s in test_jacobian_time():
        print(f"    延迟 {delay:2} 帧，{'拍图时刻' if jf == 'image' else '当前时刻'}，{name}：{describe(s)}；"
              f"估的当前深度最多差 {s['est_depth_err'] * 1000:.4f} 毫米，进孔后真实横向最大 {s['lat_max_in_hole'] * 1000:.3f} 毫米")
    v, j = test_limits_use_q_now()
    print(f"[7] 限位用当前关节角：不传 q_now 时第 {j + 1} 个关节还以 {v:.3f} 弧度/秒朝限位走，传了以后指令为 0")
    t, pauses, longest, s = test_stop_and_go_jam_without_force()
    print(f"[8] 断断续续地卡住（深 4.5 毫米处被孔沿挡住并推开，没有力信号）：第一次被挡后 {t:.2f} 秒 jammed 退回，"
          f"期间暂停 {pauses} 次，每段下降最长 {longest:.2f} 秒，最深 {s['max_depth'] * 1000:.2f} 毫米")
    pauses, s = test_repeated_pauses_without_jam_are_fine()
    print(f"[8] 没有东西挡、只是反复暂停修正（{pauses} 次）：{describe(s)}")
    (w_ok, w_bad), (o_ok, o_bad) = test_max_delay()
    print(f"[9] 合格的最大延迟：传 q_now 试到 {w_ok} 帧仍合格" + (f"，{w_bad[0]} 帧不合格（{describe(w_bad[1])}）" if w_bad else "（没有试更大的）"))
    print(f"[9] 不传 q_now：{o_ok} 帧仍合格" + (f"，{o_bad[0]} 帧不合格（{describe(o_bad[1])}）" if o_bad else ""))
    print("延迟和断续卡住的核对通过")
