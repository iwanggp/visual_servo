"""核对“小力持续接触”检查（失败原因 contact_sustained）。

两部分：
1. 离线回放：把仿真闭环里录下来的力序列（testdata_contact_force.json，来源见文件里的 source）逐帧喂给
   SoftContactDetector，看会不会触发、在多深触发。**回放不等于闭环**：触发之后算法会退回，后面的运动和力
   都会跟录下来的不一样，这里没有模拟；回放只能说明“按录下来的力，到哪一帧会触发”。
2. 假世界里的闭环单元测试（tube_insert_testbed.py，没有碰撞，力是人为给的）。
"""
import json
import os

import numpy as np

from tube_insert import InsertParams, SoftContactDetector, TubeInsertController
from tube_insert_testbed import DT, Rack, run

DEG = np.pi / 180
RACK = Rack(0.03, -0.03, 10 * DEG)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testdata_contact_force.json")


def replay(force, threshold, frames, window):
    """返回触发的那一帧（下插阶段里从 0 数起）；没触发返回 None。"""
    det = SoftContactDetector(threshold, frames, window)
    for k, f in enumerate(force):
        if det.update(f):
            return k
    return None


def longest_run(force, threshold):
    best = n = 0
    for f in force:
        n = n + 1 if f > threshold else 0
        best = max(best, n)
    return best


def most_in_window(force, threshold, window):
    over = np.array([f > threshold for f in force], dtype=int)
    return int(np.convolve(over, np.ones(window, dtype=int)).max())


# ---------- 1. 离线回放 ----------
def test_replay_recorded_forces():
    p = InsertParams()
    records = json.load(open(DATA, encoding="utf-8"))["records"]
    rows = []
    for r in records:
        k = replay(r["force"], p.soft_contact_force, p.soft_contact_frames, p.soft_contact_window)
        row = dict(r, trigger=k, max_force=max(r["force"]),
                   run=longest_run(r["force"], p.soft_contact_force),
                   win=most_in_window(r["force"], p.soft_contact_force, p.soft_contact_window),
                   first_contact=next((d for f, d in zip(r["force"], r["depth_mm"]) if f > p.soft_contact_force),
                                      None))
        if k is not None:
            row["trigger_depth"], row["trigger_lat"] = r["depth_mm"][k], r["lat_truth_mm"][k]
        rows.append(row)
        if r["kind"] == "短暂接触":
            assert k is None, f"{r['file']} 第 {r['trial']} 次是短暂接触，不应当触发"
            assert row["win"] <= p.soft_contact_frames - 2, "短暂接触离触发应当还有余量"
        else:
            assert k is not None, f"{r['file']} 第 {r['trial']} 次碰壁仍报成功，应当触发"
            assert max(r["force"][:k + 1]) < p.contact_force_max, "触发之前力没有到过大力门槛"
    wrong = [r for r in rows if r["kind"] == "误报成功"]
    assert len(wrong) == 5 and max(r["trigger_depth"] for r in wrong) < 30.0
    # 只数连续帧会怎样：同样的门槛和帧数，五次里也都能触发；但门槛换成 0.3 牛时，
    # 第 9 次（接触断断续续）最长只连续 5 帧，窗口里却有 11 帧
    choppy = next(r for r in rows if r["file"] == "handeye_trans.json" and r["trial"] == 9)
    assert longest_run(choppy["force"], 0.3) == 5 and most_in_window(choppy["force"], 0.3, 25) == 11
    # 全是 0 的力（正常插入的记录都是这样）：不触发
    assert replay([0.0] * 500, p.soft_contact_force, p.soft_contact_frames, p.soft_contact_window) is None
    return rows


def test_threshold_sensitivity():
    """门槛和帧数各换几个值，五次误报成功还触发几次、两次短暂接触误触发几次。"""
    records = json.load(open(DATA, encoding="utf-8"))["records"]
    wrong = [r for r in records if r["kind"] == "误报成功"]
    brief = [r for r in records if r["kind"] == "短暂接触"]
    rows = []
    for thr in (0.1, 0.2, 0.3, 0.5):
        for frames in (3, 5, 8, 12):
            caught = sum(replay(r["force"], thr, frames, 25) is not None for r in wrong)
            false = sum(replay(r["force"], thr, frames, 25) is not None for r in brief)
            consecutive = sum(longest_run(r["force"], thr) >= frames for r in wrong)
            rows.append((thr, frames, caught, false, consecutive))
    default = next(r for r in rows if r[0] == 0.2 and r[1] == 5)
    assert default[2] == 5 and default[3] == 0
    return rows


# ---------- 2. 闭环单元测试 ----------
def params(**kw):
    d = dict(insert_depth=0.060)
    d.update(kw)
    return InsertParams(**d)


def lateral_force(newtons, when):
    """when(log) 为真时给一个横向的力（相机系 X 方向），否则是 0。"""
    return lambda k, log, blocked, a_h: np.array([newtons, 0.0, 0.0]) if when(log) else np.zeros(3)


def phases(log):
    ph = log["phase"]
    return [ph[0]] + [b for a, b in zip(ph, ph[1:]) if a != b]


def test_sustained_small_force_retreats():
    """管尖进孔 5 毫米以后一直有 0.5 牛的力（远小于 5 牛），退回时力也还在：contact_sustained，退到孔口上方。"""
    p = params()
    log, out = run(TubeInsertController(p), RACK,
                   force=lateral_force(0.5, lambda log: bool(log["depth"]) and log["depth"][-1] > 0.005))
    assert out.status == "failed" and out.reason == "contact_sustained" and out.retreated
    assert phases(log) == ["approach", "align", "insert", "retreat", "failed"]
    first = next(k for k, d in enumerate(log["depth"]) if d > 0.005)
    stop = log["phase"].index("retreat")
    assert stop - first <= p.soft_contact_frames + 1
    assert max(log["depth"]) < 0.005 + 0.002, "应当在刚开始接触后不久就停止下插"
    assert log["depth"][-1] < -p.hover_height + p.align_height_tol + 1e-4 and np.all(out.qd == 0)
    return (stop - first) * DT, max(log["depth"]), log["depth"][-1]


def test_intermittent_contact_still_caught():
    """接触断断续续（每 4 帧里碰 1 帧，0.5 牛）：从来没有连续 2 帧，窗口里攒够 5 帧照样触发。"""
    p = params()
    log, out = run(TubeInsertController(p), RACK,
                   force=lambda k, log, b, a_h: np.array([0.5, 0, 0]) if (log["depth"] and log["depth"][-1] > 0.005
                                                                         and k % 4 == 0) else np.zeros(3))
    assert out.status == "failed" and out.reason == "contact_sustained" and out.retreated
    return max(log["depth"])


def test_brief_spike_does_not_trigger():
    """一共只碰了 3 帧（1 牛），再加几帧低于门槛的 0.15 牛：照样插到位。"""
    p = params()
    hit = {"n": 0}

    def force(k, log, blocked, a_h):
        if not log["depth"] or log["phase"][-1] != "insert":
            return np.zeros(3)
        d = log["depth"][-1]
        if d > 0.006 and hit["n"] < 3:
            hit["n"] += 1
            return np.array([1.0, 0, 0])
        if 0.020 < d < 0.030:
            return np.array([0.15, 0, 0])          # 低于 0.2 牛的门槛，持续约 1 秒
        return np.zeros(3)
    log, out = run(TubeInsertController(p), RACK, force=force)
    assert hit["n"] == 3 and out.status == "done" and out.reason == ""
    assert abs(log["depth"][-1] - p.insert_depth) < p.depth_tol + 1e-4
    return out.t_total


def test_zero_force_and_no_force_signal_unchanged():
    """力一直是 0、没有力信号（None）、关掉检查：三种情况每一帧的关节速度指令都完全一样，都插到位。"""
    p = params()
    zero = lambda k, log, blocked, a_h: np.zeros(3)
    log_none, out_none = run(TubeInsertController(p), RACK)
    log_zero, out_zero = run(TubeInsertController(p), RACK, force=zero)
    log_off, out_off = run(TubeInsertController(params(soft_contact_force=None)), RACK, force=zero)
    for log, out in ((log_zero, out_zero), (log_off, out_off)):
        assert out.status == "done" and len(log["qd"]) == len(log_none["qd"])
        assert np.array_equal(np.array(log["qd"]), np.array(log_none["qd"]))
    assert out_none.status == "done"
    # 没有力信号时，即使实际上在蹭也查不出来（这是局限，不是想要的）：这里没有办法给力，所以就是正常插到位
    return out_none.t_total, len(log_none["qd"])


def test_no_done_while_touching_at_depth():
    p = params()
    near = p.insert_depth - p.depth_tol - 0.0002       # 快到深度时才开始碰

    # (a) 快到深度时碰了 3 帧就松开：到深度那一帧不报 done，等窗口清空（约 0.5 秒）再报
    hit = {"n": 0}

    def brief(k, log, blocked, a_h):
        if log["depth"] and log["phase"][-1] == "insert" and log["depth"][-1] > near and hit["n"] < 3:
            hit["n"] += 1
            return np.array([0.5, 0, 0])
        return np.zeros(3)
    log, out = run(TubeInsertController(p), RACK, force=brief)
    ref_log, ref = run(TubeInsertController(p), RACK)
    assert hit["n"] == 3 and out.status == "done"
    waited = out.t_total - ref.t_total
    assert 0.3 < waited < p.soft_contact_window * DT + 0.1, "应当等到窗口里没有接触帧了才报 done"
    # 等的时候没有再往下走
    k_reach = next(k for k, d in enumerate(log["depth"]) if d >= p.insert_depth - p.depth_tol)
    assert max(log["depth"]) - log["depth"][k_reach] < 1e-4 and not any(log["descending"][k_reach + 1:])
    # (b) 到了深度还一直碰着：不报 done，攒够帧数后 contact_sustained 退回
    log2, out2 = run(TubeInsertController(p), RACK,
                     force=lateral_force(0.5, lambda log: bool(log["depth"]) and log["phase"][-1] == "insert"
                                         and log["depth"][-1] > near))
    assert out2.status == "failed" and out2.reason == "contact_sustained" and out2.retreated
    assert "done" not in log2["phase"]
    return waited, max(log2["depth"])


def test_disabled_restores_old_behaviour():
    """soft_contact_force=None：一路 0.5 牛也照旧插到底报 done（原来的行为）；5 牛大力检查不受影响。"""
    off = params(soft_contact_force=None)
    always = lateral_force(0.5, lambda log: bool(log["depth"]) and log["depth"][-1] > 0.005)
    log, out = run(TubeInsertController(off), RACK, force=always)
    assert out.status == "done" and out.reason == ""
    log, out = run(TubeInsertController(off), RACK,
                   force=lateral_force(8.0, lambda log: bool(log["depth"]) and log["depth"][-1] > 0.005))
    assert out.reason == "contact_force"
    # 开着的时候，大力仍然归 contact_force（先查大力）
    log, out = run(TubeInsertController(params()), RACK,
                   force=lateral_force(8.0, lambda log: bool(log["depth"]) and log["depth"][-1] > 0.005))
    assert out.reason == "contact_force" and out.retreated
    return True


def test_retreat_not_blocked_by_rubbing():
    """退回途中管壁一直在蹭（1 牛横向，外加沿孔轴 1 牛的摩擦，都不到 5 牛）：照样退到位。
    退回途中被拽住（沿孔轴指向孔里 8 牛）：原地停下，原因保持 contact_sustained。"""
    p = params()

    def rubbing(pull):
        def f(k, log, blocked, a_h):
            if not log["depth"] or log["depth"][-1] <= 0.005 and log["phase"][-1] != "retreat":
                return np.zeros(3)
            if log["phase"][-1] == "retreat":
                return np.array([1.0, 0, 0]) + pull * a_h
            return np.array([0.5, 0, 0])
        return f
    log, out = run(TubeInsertController(p), RACK, force=rubbing(1.0))
    assert out.reason == "contact_sustained" and out.retreated
    log2, out2 = run(TubeInsertController(p), RACK, force=rubbing(8.0))
    assert out2.status == "failed" and out2.reason == "contact_sustained" and not out2.retreated
    return log["depth"][-1], log2["depth"][-1]


def test_only_checked_while_inserting():
    """粗对准、精对准时有 0.5 牛的小力：不触发（这条只在下插阶段查），进入下插后力消失，插到位。"""
    log, out = run(TubeInsertController(params()), RACK,
                   force=lateral_force(0.5, lambda log: not log["phase"] or log["phase"][-1] in ("approach", "align")))
    assert out.status == "done"
    return out.t_total


if __name__ == "__main__":
    p = InsertParams()
    print(f"默认：soft_contact_force = {p.soft_contact_force} 牛，soft_contact_frames = {p.soft_contact_frames}，"
          f"soft_contact_window = {p.soft_contact_window} 帧")
    print("[1] 离线回放录下来的力（回放不是闭环：触发之后的运动没有真的发生）")
    print("    记录                   类别                  最大力  超过门槛最长连续  窗口里最多  第一次超门槛的深度  是否触发  触发时深度  触发时真实横向  原记录最后横向")
    for r in test_replay_recorded_forces():
        trig = (f"是   {r['trigger_depth']:6.1f} 毫米   {r['trigger_lat']:5.2f} 毫米" if r["trigger"] is not None
                else "否        —            —    ")
        first = f"{r['first_contact']:5.1f} 毫米" if r["first_contact"] is not None else "   —    "
        print(f"    {r['file'][:-5]:14s} 第 {r['trial']:2d} 次  {r['kind']:<12s}  {r['max_force']:5.2f} 牛  {r['run']:6d} 帧      "
              f"{r['win']:4d} 帧      {first}        {trig}     {r['final_lateral_mm']:5.2f} 毫米")
    print("[1] 换门槛和帧数（窗口 25 帧）：五次误报成功里触发几次 / 两次短暂接触里误触发几次 / 只数连续帧时五次里触发几次")
    for thr, frames, caught, false, consecutive in test_threshold_sensitivity():
        mark = "  <- 默认" if (thr, frames) == (0.2, 5) else ""
        print(f"      门槛 {thr:.1f} 牛、{frames:2d} 帧：{caught}/5，{false}/2，{consecutive}/5{mark}")
    t, deepest, final = test_sustained_small_force_retreats()
    print(f"[2] 持续 0.5 牛：开始接触后 {t:.2f} 秒转入退回，最深 {deepest * 1000:.2f} 毫米，退到孔口上方 {-final * 1000:.1f} 毫米，contact_sustained")
    print(f"[2] 断断续续（每 4 帧碰 1 帧）：也触发，最深 {test_intermittent_contact_still_caught() * 1000:.2f} 毫米")
    print(f"[2] 只碰 3 帧（1 牛）加 1 秒低于门槛的 0.15 牛：{test_brief_spike_does_not_trigger():.2f} 秒插到位")
    T, n = test_zero_force_and_no_force_signal_unchanged()
    print(f"[2] 力为 0、没有力信号、关掉检查：{n} 帧的关节速度指令逐帧完全相同，{T:.2f} 秒插到位")
    waited, deepest = test_no_done_while_touching_at_depth()
    print(f"[2] 快到深度时碰了 3 帧：到深度后多等 {waited:.2f} 秒才报 done，等的时候不再往下；一直碰着：不报 done，"
          f"contact_sustained 退回（最深 {deepest * 1000:.2f} 毫米）")
    test_disabled_restores_old_behaviour()
    print("[2] soft_contact_force=None：一路 0.5 牛照旧报 done；8 牛不管开关都归 contact_force")
    a, b = test_retreat_not_blocked_by_rubbing()
    print(f"[2] 退回途中一直蹭（不到 5 牛）：退到孔口上方 {-a * 1000:.1f} 毫米；被 8 牛拽住：停在深 {b * 1000:.1f} 毫米处，原因仍是 contact_sustained")
    print(f"[2] 粗对准、精对准时的小力不触发：{test_only_checked_while_inserting():.2f} 秒插到位")
    print("contact_sustained 核对通过")
