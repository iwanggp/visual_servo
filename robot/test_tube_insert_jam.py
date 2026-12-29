"""“no_progress”（下插阶段按时间看净下降量）的核对。

三部分：
1. NetDescentCheck 的单元测试。
2. 真实记录回放（testdata_jam_real.json，来源见文件里的 source）：把仿真闭环里每一帧“按关节角算出的管尖下降量”
   和控制器当时发的下降指令喂给 NetDescentCheck（和控制器里用的是同一个类）。
   **回放能说明的**：这些记录里如果当时就有这条判断，它会在哪一帧触发、正常插入时会不会误触发。
   **回放不能说明的**：触发之后控制器会转入退回，后面的运动并没有真的发生；触发之前的运动是旧算法（9eca374）
   跑出来的，新旧算法在触发之前行为相同（新判断在触发前不改变任何输出），所以触发时刻可信。
   review_block.json、smoke.json 的记录没有每帧的指令量，回放时按“每帧都该下降 insert_speed × dt”算，
   这是该下降量的上限：对误触发来说是偏严的假设，对卡住的记录来说等于只看净下降量 < jam_net_travel 那一条。
3. 假世界（没有碰撞，卡住的样子是照记录人为设定的）：旧判断判不出、新判断能判出；以及不应该误判的各种情形。
"""
import json
import os

import numpy as np

from tube_insert import InsertParams, NetDescentCheck, TubeInsertController
from tube_insert_testbed import DT, QD_MAX
from test_tube_insert_delay import RACK, TARGET, ok, params, run_loop, summary

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testdata_jam_real.json")
P0 = InsertParams()
STEP_MM = 0.2          # 记录里 insert_speed × dt = 10 毫米/秒 × 0.02 秒


# ---------- 1. 单元测试 ----------
def test_net_descent_check_unit():
    def first_trigger(pairs, frames=100, travel=1.0, ratio=0.3):
        chk = NetDescentCheck(frames, travel, ratio)
        for k, (e, a) in enumerate(pairs):
            if chk.update(e, a):
                return k
        return None
    # 正常下降：不触发
    assert first_trigger([(0.2, 0.2)] * 400) is None
    # 窗口没攒满不判断：前 99 帧完全不动也不触发，第 100 帧触发
    assert first_trigger([(0.2, 0.0)] * 99) is None
    assert first_trigger([(0.2, 0.0)] * 100) == 99
    # 先正常走，然后完全停住（指令还在）：窗口里还剩不到 5 个走动的帧（净下降 < 1 毫米）时触发，即停住后第 96 帧左右
    assert first_trigger([(0.2, 0.2)] * 200 + [(0.2, 0.0)] * 200) in (200 + 94, 200 + 95)
    # 顶一下退一下：每 50 帧里 3 帧各走 0.12，其余 47 帧各退 0.008，净下降约 0
    cyc = [(0.2, 0.12)] * 3 + [(0.2, -0.008)] * 47
    assert first_trigger([(0.2, 0.2)] * 200 + cyc * 10) is not None
    # 慢但一直在走（每帧指令和实际都是 0.004 毫米 = 0.2 毫米/秒）：净下降 0.4 毫米 < 1 毫米，但不小于该下降量的三成
    assert first_trigger([(0.004, 0.004)] * 1000) is None
    # 同样慢，但实际只走了指令的两成：触发
    assert first_trigger([(0.004, 0.0008)] * 1000) == 99
    # 到了深度在等（该下降量 0、实际 0）：0 < 0 不成立，不触发
    assert first_trigger([(0.2, 0.2)] * 150 + [(0.0, 0.0)] * 300) is None
    # reset 之后重新攒
    chk = NetDescentCheck(10, 1.0, 0.3)
    for _ in range(9):
        chk.update(0.2, 0.0)
    chk.reset()
    assert not any(chk.update(0.2, 0.0) for _ in range(9)) and chk.update(0.2, 0.0)


# ---------- 2. 真实记录回放 ----------
def load():
    return json.load(open(DATA, encoding="utf-8"))["records"]


def replay(rec, net_time=P0.jam_net_time, travel_mm=P0.jam_net_travel * 1000, ratio=P0.jam_ratio):
    """返回触发的那一帧在下插阶段里的序号（没触发是 None），以及全程最小的窗口净下降量（毫米）。"""
    chk = NetDescentCheck(np.ceil(net_time / DT), travel_mm, ratio)
    last, hit, acts = None, None, rec["act_mm"]
    for k, act in enumerate(acts):
        if "cmd_mm" in rec:
            cmd = rec["cmd_mm"][k]
            if cmd is not None:
                expected = last = cmd
            elif rec["paused"][k]:
                expected = last if last is not None else STEP_MM
            else:
                expected = 0.0
        else:
            expected = STEP_MM
        if chk.update(expected, act) and hit is None:
            hit = k + 1               # 控制器在下一帧开头才拿到这一帧的位移
    n = int(np.ceil(net_time / DT))
    c = np.concatenate([[0.0], np.cumsum(acts)])
    net_min = float((c[n:] - c[:-n]).min()) if len(c) > n else float("nan")
    return hit, net_min


def first_contact(rec):
    return next((k for k, f in enumerate(rec["force"]) if f > 0.05), None)


def test_replay_stuck_records():
    """孔位写错 2 毫米、不给力信号：8 个方向（jam_real_diag.json）加上 review_block 第 6 次、smoke 第 12 次。
    记录里（算法 9eca374）除了刚碰到就顶死的那一次是 jammed，其余都拖到了下插超时或 misaligned。
    断言：no_progress 在第一次接触后 3.2 秒内触发（顶死那次记录到 jammed 为止，no_progress 还没来得及看）。"""
    rows = []
    for rec in load():
        if not (rec["no_force"] and rec["target_err_mm"] == 2.0):
            continue
        hit, _ = replay(rec)
        c = first_contact(rec)
        row = dict(file=rec["file"], trial=rec["trial"], dir=rec["target_err_dir"], reason_old=rec["reason"],
                   t_old=(len(rec["act_mm"]) - c) * DT, has_cmd="cmd_mm" in rec)
        if rec["reason"] == "jammed":
            assert hit is None
            row.update(t_new=None, depth=None, fmax=max(rec["force"]))
        else:
            assert hit is not None, row
            row.update(t_new=(hit - c) * DT, depth=rec["depth_truth_mm"][min(hit, len(rec["act_mm"]) - 1)],
                       fmax=max(rec["force"][:hit]),
                       desc=sum(1 for x in rec.get("cmd_mm", [])[c:hit] if x is not None))
            assert 1.5 <= row["t_new"] <= 3.2, row
            assert row["t_new"] < row["t_old"] - 8.0
            # 这条判断只是缩短压住的时间：最大力出现在刚碰到的时候，触发之前就已经发生了
            assert row["fmax"] == max(rec["force"])
        rows.append(row)
    assert len(rows) == 10 and sum(r["reason_old"] == "jammed" for r in rows) == 1
    return rows


def test_replay_normal_records():
    """正常插入（报 done 的）18 次：jam_real_diag 的 8 次（有每帧指令）、smoke 的 8 次（其中 4 次加了 10、20 帧延迟）、
    review_block 的 2 次。断言：一次都不触发，而且任何 2 秒窗口的净下降量都在 10 毫米以上（门槛 1 毫米）。"""
    rows = []
    for rec in load():
        if rec["status"] != "done":
            continue
        hit, net_min = replay(rec)
        assert hit is None, (rec["file"], rec["trial"])
        assert net_min > 10.0, (rec["file"], rec["trial"], net_min)
        rows.append((rec["file"], rec["trial"], rec["label"], net_min))
    assert len(rows) == 18
    return rows


def test_replay_other_records():
    """其余记录。
    给了力信号、由 contact_force / contact_sustained 结束的 8 次：它们碰到后 0.1 秒内就结束了，no_progress 不触发。
    孔位写错 5、10 毫米、不给力信号的 2 次（review_block 第 7、8 次）：记录里是 jammed，但在接触后 2 秒以上
    才判出来；no_progress 会在 2 秒左右先触发。"""
    n, late = 0, []
    for rec in load():
        if rec["status"] == "done" or (rec["no_force"] and rec["target_err_mm"] == 2.0):
            continue
        hit, c = replay(rec)[0], first_contact(rec)
        if rec["no_force"]:
            assert rec["reason"] == "jammed" and hit is not None
            t_old, t_new = (len(rec["act_mm"]) - c) * DT, (hit - c) * DT
            assert 1.5 <= t_new <= 2.5 and t_new < t_old
            late.append((rec["file"], rec["trial"], rec["target_err_mm"], t_old, t_new))
        else:
            assert hit is None, (rec["file"], rec["trial"])
            n += 1
    assert n == 8 and len(late) == 2
    return n, late


def sweep_defaults():
    """窗口长度和门槛的取值：卡住的 9 次最晚多久触发、正常的 18 次误触发几次。只打印，默认值那一格有断言（见上）。"""
    recs = load()
    stuck = [r for r in recs if r["no_force"] and r["target_err_mm"] == 2.0 and r["reason"] != "jammed"]
    normal = [r for r in recs if r["status"] == "done"]
    table = []
    for net_time in (0.5, 1.0, 1.5, 2.0, 3.0):
        for travel in (0.5, 1.0, 2.0):
            ts = []
            for r in stuck:
                hit, _ = replay(r, net_time, travel)
                ts.append(None if hit is None else (hit - first_contact(r)) * DT)
            false = sum(replay(r, net_time, travel)[0] is not None for r in normal)
            table.append((net_time, travel, ts, false))
    return table


# ---------- 3. 假世界 ----------
def contact_to_retreat(log):
    first = log["blocked"].index(True)
    stop = log["phase"].index("retreat") if "retreat" in log["phase"] else len(log["phase"])
    return first, stop


def test_rim_cycle_and_hold():
    """照记录设定的两种卡住（见 run_loop 的 block_mode）：
    "rim" 顶一下（走指令的六成）、暂停、被顶回来，如此反复；"hold" 碰到以后一直暂停。
    关掉 no_progress（= 9eca374 的行为）：两种都拖到 timeout_insert；默认参数：2 秒多一点就以 no_progress 退回。"""
    res = {}
    for mode in ("rim", "hold"):
        log0, out0 = run_loop(0, block_depth=0.004, block_mode=mode, p=params(jam_net_time=None))
        first, stop = contact_to_retreat(log0)
        assert out0.status == "failed" and out0.reason == "timeout_insert"
        desc = [log0["descending"][k] for k in range(first, stop)]
        ratio = None
        if mode == "rim":
            d = np.array(log0["depth"])
            down = [d[k + 1] - d[k] for k in range(first, stop - 1) if log0["descending"][k]]
            back = [d[k + 1] - d[k] for k in range(first, stop - 1) if not log0["descending"][k]]
            ratio = sum(down) / (sum(desc) * P0.insert_speed * DT)
            assert sum(desc) >= 20 and 0.5 < ratio < 0.7 and sum(back) < -0.002, "应当确实是顶一下退一下"
        else:
            assert sum(desc) < 15, "应当确实是几乎一直暂停"
        log1, out1 = run_loop(0, block_depth=0.004, block_mode=mode)
        f1, s1 = contact_to_retreat(log1)
        assert out1.status == "failed" and out1.reason == "no_progress" and out1.retreated, (mode, out1.reason)
        assert (s1 - f1) * DT < 2.5
        res[mode] = ((stop - first) * DT, sum(desc), ratio, (s1 - f1) * DT, log1["depth"][-1])
    return res


def pause_run(drift_time, lag=None, delay=0, pass_now=True, steps=6000, **kw):
    """下插到一半（进入下插 2 秒后）架子先被横着碰开 0.65 毫米，接着以 0.65 毫米/秒继续漂 drift_time 秒，然后停住。
    漂的时候估的横向偏差落在暂停门槛（0.6）和退回门槛（0.8）之间（增益 1 时跟踪的稳态偏差 = 漂的速度 ÷ 增益），
    控制器一直暂停着跟；停住以后修回来、继续插。没有东西挡着。返回（实际连续暂停了多久, 结果摘要）。"""
    def rack_at(k, log):
        n = sum(1 for ph in log["phase"] if ph == "insert")
        return RACK.shifted([0.00065 * (float(n > 100) + float(np.clip((n - 100) * DT, 0.0, drift_time))), 0, 0])
    log, out = run_loop(delay, pass_now=pass_now, lag=lag, rack_at=rack_at, p=params(**kw), steps=steps)
    ins = [k for k, ph in enumerate(log["phase"]) if ph == "insert"]
    longest = n = 0
    for k in ins[1:]:
        n = 0 if log["descending"][k] else n + 1
        longest = max(longest, n)
    s = summary(log, out)
    s["final_lateral_to_rack"] = log["lateral"][-1]
    return longest * DT, s


def test_pause_duration_sweep():
    """正常的暂停修正（没有东西挡着）能容忍多久：暂停时长从 0.5 秒扫到 3 秒以上。
    按道理：2 秒窗口里除了暂停还剩 (2 - 暂停时长) 秒在以 10 毫米/秒下降，净下降不到 1 毫米就触发，
    所以暂停超过 1.9 秒左右会被判 no_progress。
    断言：暂停不超过 1.8 秒的都插到位（done，深度合格）；架子漂 2 秒以上的以 no_progress 退回；
    关掉 no_progress 以后最长的那个也能插到位（说明它确实只是暂停，没有别的问题）。"""
    rows = []
    for drift in (0.4, 0.9, 1.3, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.5, 3.0):
        pause, s = pause_run(drift)
        rows.append((drift, pause, s["status"], s["reason"]))
        if pause <= 1.8:
            assert s["status"] == "done" and abs(s["final_depth"] - TARGET) < 0.0006, (drift, pause, s)
        if drift >= 2.0:      # 被判的那些，量到的暂停时长只到触发为止（之后转入退回了）
            assert s["reason"] == "no_progress" and s["retreated"] and pause > 1.8, (drift, pause, s)
        assert s["status"] == "done" or s["reason"] == "no_progress", (drift, pause, s)
    assert min(p for _, p, st, _ in rows) <= 0.6, rows
    tolerated = max(p for _, p, st, _ in rows if st == "done")
    refused = min(p for _, p, st, _ in rows if st != "done")
    assert tolerated >= 1.7 and refused > tolerated
    pause, s = pause_run(3.0, jam_net_time=None)
    assert s["status"] == "done" and pause > 3.0
    return rows, tolerated, refused, pause


def test_pause_with_lag_and_delay():
    """暂停 1 秒多，再叠加跟踪滞后（0.1、0.3 秒）或图像延迟（10、20 帧，传 q_now；6 帧，不传）：仍然插到位。
    有滞后或延迟时跟着漂的架子会多偏一些，超过 0.8 毫米的退回门槛（那是 misaligned，和这里要看的无关），
    所以这一条把退回门槛放到 3 毫米，只看 no_progress 会不会被“暂停 + 滞后 / 延迟”骗到。"""
    rows = []
    for name, kw in (("滞后 0.1 秒", dict(lag=0.1)), ("滞后 0.3 秒", dict(lag=0.3)),
                     ("延迟 10 帧，传 q_now", dict(delay=10)), ("延迟 20 帧，传 q_now", dict(delay=20)),
                     ("延迟 6 帧，不传 q_now", dict(delay=6, pass_now=False))):
        pause, s = pause_run(1.2, insert_lat_abort=0.003, **kw)
        assert s["status"] == "done" and 1.0 < pause <= 1.85, (name, pause, s)
        rows.append((name, pause, s["final_depth"]))
    return rows


def test_slow_but_moving():
    """慢但一直在走，不应判为卡住。为了少跑些帧，这一条把插深设成 5 毫米（从孔口上方 20 毫米下到孔里 5 毫米），
    超时放宽到够它走完。
    a. 关节限速压到 0.0005 弧度/秒（下插速度被压到约 0.2 毫米/秒，2 秒净下降约 0.4 毫米，低于 jam_net_travel）；
    b. 下插速度参数设成 0.3、0.1 毫米/秒；
    c. 下插速度 0.3 毫米/秒，中途再暂停约 1.3 秒。
    都要插到位。净下降量低于 1 毫米时靠的是“不小于该下降量的三成”那一条。"""
    rows = []
    long = dict(insert_depth=0.005, approach_timeout=4000, align_timeout=4000, insert_timeout=4000)
    log, out = run_loop(0, p=params(**long), qd_max=0.0005, steps=60000)
    ins = [k for k, ph in enumerate(log["phase"]) if ph == "insert"]
    d = np.array(log["depth"])[ins]
    speed = float(np.median(np.diff(d)) / DT)
    assert out.status == "done" and speed < 0.0004, (out.reason, speed)
    rows.append(("关节限速 0.0005 弧度/秒", speed, out.status))
    for v in (0.0003, 0.0001):
        log, out = run_loop(0, p=params(insert_speed=v, **long), steps=60000)
        assert out.status == "done", (v, out.reason)
        rows.append((f"insert_speed {v * 1000:g} 毫米/秒", v, out.status))
    pause, s = pause_run(1.2, steps=60000, insert_speed=0.0003, **long)
    assert s["status"] == "done" and pause > 0.8, (pause, s)
    rows.append((f"insert_speed 0.3 毫米/秒 + 暂停 {pause:.2f} 秒", 0.0003, s["status"]))
    return rows


def test_blind_and_near_depth():
    """盲插（进入下插后一直看不到码）和快到深度时的减速：插到位，不触发。
    另外：到了深度以后停着不动 5 秒（hold_last），状态保持 done。"""
    def blind(k, log):
        return not (log["phase"] and log["phase"][-1] == "insert")
    log, out = run_loop(0, visible=blind)
    s = summary(log, out)
    assert ok(s), s
    # 快到深度：最后 2 毫米里速度按 axial_gain × 剩余量 减下来，最后一个 2 秒窗口的净下降仍然远大于门槛
    ins = [k for k, ph in enumerate(log["phase"]) if ph == "insert"]
    d = np.array(log["depth"])[ins]
    last_window = float(d[-1] - d[-101])
    assert last_window > 0.01
    return s, last_window


def test_can_be_disabled_and_tuned():
    """jam_net_time=None 关掉（见上面各条）；窗口调短到 1 秒，"hold" 的情形 1 秒出头就退回。"""
    log, out = run_loop(0, block_depth=0.004, block_mode="hold", p=params(jam_net_time=1.0))
    first, stop = contact_to_retreat(log)
    assert out.reason == "no_progress" and (stop - first) * DT < 1.5
    return (stop - first) * DT


if __name__ == "__main__":
    test_net_descent_check_unit()
    print("[1] NetDescentCheck 单元测试通过（窗口没满不判、停住后多久触发、顶一下退一下、慢但在走、到深度等待、reset）")

    rows = test_replay_stuck_records()
    print("[2] 回放：孔位写错 2 毫米、不给力信号（记录来自算法 9eca374；时间都从第一次接触算起）")
    print("    记录                        方向   记录里的结局（多久）        no_progress 多久触发  触发前下降帧  触发时深度  触发前最大力")
    for r in rows:
        new = "（jammed 已先触发）" if r["t_new"] is None else f"{r['t_new']:.2f} 秒"
        extra = "" if r["t_new"] is None else (f"{r['desc']:>8d}" if r["has_cmd"] else "   （没记）") + \
            f"    {r['depth']:.2f} 毫米   {r['fmax']:.1f} 牛"
        if r["t_new"] is None:
            extra = f"                                  {r['fmax']:.1f} 牛"
        print(f"    {r['file']:<20s} 第 {r['trial']:>2d} 次  {r['dir']:>4.0f}°  {r['reason_old']:<15s}{r['t_old']:>6.2f} 秒   {new:<18s}{extra}")
    ts = [r["t_new"] for r in rows if r["t_new"] is not None]
    olds = [r["t_old"] for r in rows if r["t_new"] is not None]
    print(f"    9 次拖到超时或 misaligned 的：no_progress 在接触后 {min(ts):.2f} ~ {max(ts):.2f} 秒触发"
          f"（记录里是 {min(olds):.2f} ~ {max(olds):.2f} 秒）；最大接触力都出现在触发之前，这条判断减不了它")
    rows = test_replay_normal_records()
    worst = min(rows, key=lambda r: r[3])
    print(f"[2] 回放：正常插入 {len(rows)} 次，误触发 0 次；2 秒窗口净下降量最小 {worst[3]:.2f} 毫米"
          f"（{worst[0]} 第 {worst[1]} 次，{worst[2]}；门槛 1 毫米）")
    n, late = test_replay_other_records()
    print(f"[2] 回放：给了力信号的 {n} 次（碰到后很快由 contact_force / contact_sustained 结束），结束之前 no_progress 没有触发")
    for fname, trial, err, t_old, t_new in late:
        print(f"[2] 回放：{fname} 第 {trial} 次（孔位写错 {err:g} 毫米、不给力信号）：记录里接触后 {t_old:.2f} 秒 jammed，"
              f"no_progress 会在 {t_new:.2f} 秒先触发")
    print("[2] 窗口长度 × 门槛：卡住的 9 次里最晚多久触发（没触发的次数） / 正常 18 次里误触发的次数")
    for net_time, travel, ts, false in sweep_defaults():
        miss = sum(t is None for t in ts)
        hit = [t for t in ts if t is not None]
        late = f"{max(hit):.2f} 秒" if hit else "  -  "
        mark = "  <- 默认" if (net_time, travel) == (2.0, 1.0) else ""
        print(f"    {net_time:.1f} 秒, {travel:.1f} 毫米：最晚 {late}（没触发 {miss} 次） / 误触发 {false} 次{mark}")

    res = test_rim_cycle_and_hold()
    t0, n, ratio, t1, depth = res["rim"]
    print(f"[3] 假世界“顶一下、暂停、被顶回来”：关掉 no_progress（= 9eca374）接触后 {t0:.2f} 秒到 timeout_insert，"
          f"期间 {n} 个下降帧、实际/指令 {ratio:.2f}；默认参数 {t1:.2f} 秒后 no_progress，退到孔口上方 {-depth * 1000:.1f} 毫米")
    t0, n, _, t1, depth = res["hold"]
    print(f"[3] 假世界“碰到以后一直暂停”：关掉 no_progress 接触后 {t0:.2f} 秒到 timeout_insert，期间只有 {n} 个下降帧；"
          f"默认参数 {t1:.2f} 秒后 no_progress，退到孔口上方 {-depth * 1000:.1f} 毫米")
    rows, tolerated, refused, long_pause = test_pause_duration_sweep()
    print("[3] 正常暂停修正能容忍多久（架子横着漂，控制器暂停着跟，没有东西挡）：")
    for drift, pause, status, reason in rows:
        note = "" if status == "done" else "（暂停到这时被判，之后退回）"
        print(f"    漂 {drift:.1f} 秒 -> 连续暂停 {pause:.2f} 秒：{status} {reason or '-'}{note}")
    print(f"    试过的里面最长能容忍的暂停 {tolerated:.2f} 秒，暂停到 {refused:.2f} 秒就被判 no_progress；"
          f"关掉 no_progress 时暂停 {long_pause:.2f} 秒也能插到位")
    for name, pause, depth in test_pause_with_lag_and_delay():
        print(f"[3] 暂停 {pause:.2f} 秒 + {name}：done，最终深度 {depth * 1000:.2f} 毫米")
    for name, v, status in test_slow_but_moving():
        print(f"[3] 慢但在走：{name}（下插速度约 {v * 1000:.2f} 毫米/秒）：{status}")
    s, last_window = test_blind_and_near_depth()
    print(f"[3] 盲插：{s['status']}，最终深度 {s['final_depth'] * 1000:.2f} 毫米；到深度前最后 2 秒净下降 {last_window * 1000:.1f} 毫米")
    print(f"[3] jam_net_time 调到 1 秒：“一直暂停”的情形 {test_can_be_disabled_and_tuned():.2f} 秒后 no_progress")
    print("no_progress 核对通过")
