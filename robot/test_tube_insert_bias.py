"""插试管流程在“测量有固定偏差”和“测量有延迟”时会怎样。

背景：仿真那边从渲染图像里实测，码的倾角（码面朝向）有 1.6 度左右的偏差，而且主要是固定偏差，滤波去不掉；
画面比关节角晚约 1.5 帧。这里在假世界（tube_insert_testbed.py，没有碰撞）里看算法对这两件事的反应。

参数用仿真场景那组：插深 60 毫米，精对准 0.5 毫米 / 0.5 度，下插中暂停 0.6、退回 0.8 毫米。
“真实的”倾角、余量是假世界里的真值；“估的”是控制器自己输出的。
假世界里试管和架子不会碰撞，所以余量变成负数以后试管照样往下走——真的有碰撞时会怎样，这里测不到。

这个文件里有几条断言记录的是**现在的行为而不是想要的行为**（固定倾角偏差发现不了、带着歪角下插），
函数名和注释里都写明了。以后算法加了保护，这几条要跟着改。
"""
import numpy as np

from pbvs import rotvec_to_matrix
from tube_insert import InsertParams, TubeInsertController
from tube_insert_testbed import (DT, FOCAL_PX, HOLE_IN_TAG, PLATES, Q_MAX, Q_MIN, QD_MAX, TUBE_IN_CAM, Rack,
                                 camera_jacobian, compose_hole, independent_errors, planar_pose, run,
                                 tag_corners_px, taught_q, world_errors,
                                 wall_margin)

DEG = np.pi / 180
RACK = Rack(0.03, -0.03, 10 * DEG)
DIRECTIONS = [0, 45, 90, 135, 180, 225, 270, 315]      # 偏差的转轴在码面内的方向，度
BIASES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.6, 2.0]


def params(**kw):
    d = dict(insert_depth=0.060, hover_height=0.02, align_lat_tol=0.0005, align_tilt_tol=0.5 * DEG,
             insert_lat_pause=0.0006, insert_lat_abort=0.0008)
    d.update(kw)
    return InsertParams(**d)


def tilt_bias(tag, angle, direction_deg):
    """给码的姿态加一个倾角偏差：绕码面内的一根轴（方向 direction_deg）转 angle。位置不动。"""
    R, t = tag
    axis = np.array([np.cos(direction_deg * DEG), np.sin(direction_deg * DEG), 0.0])
    return R @ rotvec_to_matrix(angle * axis), t


def summarize(log, out):
    """一次运行的摘要。"""
    ph = log["phase"]
    s = dict(status=out.status, reason=out.reason, entered="insert" in ph, t_total=out.t_total,
             final_depth=log["depth"][-1], final_lateral=log["lateral"][-1])
    ins = [k for k, p in enumerate(ph) if p == "insert"]
    s["top"], s["mid"] = min(log["margin_top"]), min(log["margin_mid"])
    s["hit_depth"], s["hit_plate"] = np.nan, ""
    for k in range(len(ph)):
        if log["margin_top"][k] < 0 or log["margin_mid"][k] < 0:
            s["hit_depth"] = log["depth"][k]
            s["hit_plate"] = "顶板" if log["margin_top"][k] < 0 else "隔板"
            break
    if ins:
        s["tilt_entry"] = log["tilt"][ins[0]]
        s["tilt_max"] = max(log["tilt"][k] for k in ins)
        s["tilt_end"] = log["tilt"][ins[-1]]
        s["est_tilt_max"] = max(log["est_tilt"][k] for k in ins)
        s["est_mouth_max"] = max(log["est_mouth"][k] for k in ins) if "est_mouth" in log else np.nan
        s["lat_entry"] = log["lateral"][ins[0]]
        s["paused"] = sum(1 for k in ins if not log["descending"][k]) * DT
    else:
        for key in ("tilt_entry", "tilt_max", "tilt_end", "est_tilt_max", "est_mouth_max", "lat_entry", "paused"):
            s[key] = np.nan
    return s


# ---------- 1. 固定倾角偏差 ----------
def run_fixed_bias(bias_deg, direction_deg, **kw):
    log, out = run(TubeInsertController(params(**kw)), RACK,
                   measure=lambda tag, k: tilt_bias(tag, bias_deg * DEG, direction_deg))
    return summarize(log, out)


def test_fixed_tilt_bias_sweep():
    """扫固定倾角偏差。断言分两类：
    - 想要的：偏差 ≤ 1.0 度时 8 个方向都插到位、真实余量 > 0。
    - 现在的行为（不是想要的）：偏差 1.6、2.0 度时不会对准超时，而是带着和偏差一样大的真实倾角下插，
      控制器自己估的倾角接近 0，一路走到 done，而真实余量在隔板处已经是负的。
    """
    table = {}
    for b in BIASES:
        rows = [run_fixed_bias(b, d) for d in DIRECTIONS]
        table[b] = rows
        for r in rows:
            assert r["entered"], f"偏差 {b} 度：没有进入下插（{r['reason']}）"
            # 真实倾角 = 偏差（控制器把管轴转到了估歪的孔轴上），自己估的倾角却很小
            assert abs(r["tilt_entry"] - b * DEG) < 0.05 * DEG and r["est_tilt_max"] < 0.05 * DEG
            if b <= 1.0:
                assert r["status"] == "done" and r["top"] > 0 and r["mid"] > 0, f"偏差 {b} 度应当能插到位"
            if b >= 1.6:
                assert r["status"] == "done" and r["mid"] < 0 and r["hit_plate"] == "隔板", \
                    "现在的行为：偏差 1.6 度以上时没有任何门槛拦住，真实余量在隔板处为负"
    return table


def test_bias_where_margin_turns_negative():
    """二分法找真实余量变成负数的偏差大小（8 个方向里最差的那个）。"""
    def worst(b):
        return min(min(r["top"], r["mid"]) for r in (run_fixed_bias(b, d) for d in DIRECTIONS))
    lo, hi = 1.0, 1.6
    assert worst(lo) > 0 > worst(hi)
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        if worst(mid) > 0:
            lo = mid
        else:
            hi = mid
    # 几何上的估计：管绕孔口附近歪 b，隔板下沿深 40 毫米，轴偏 40·tan(b) + 半径·(1/cos b - 1) = 间隙 1 毫米
    z = PLATES[1][1]
    geo = np.degrees(np.arctan(0.001 / z))
    assert abs(0.5 * (lo + hi) - geo) < 0.15, "和几何估计差太多"
    return lo, hi, geo


# ---------- 2. 更接近实测的情况 ----------
def realistic_measure(rng, direction_deg, noise_px=0.07, shrink_px=0.38, bias_hover=1.6, bias_deep=0.69):
    """角点加随机噪声、四个角往里缩，单应分解出位姿；再叠加一个随高度变的倾角偏差：
    管尖在孔口上方 20 毫米时 bias_hover 度，线性变到插深 60 毫米时 bias_deep 度（范围外不再变）。

    说明：实测里的倾角偏差是怎么来的并不清楚。这里的单应分解在四角均匀内缩时不会产生倾角偏差（只让距离估远），
    所以倾角偏差是另外直接加上去的，方向固定为 direction_deg，这是我的假设。
    """
    def measure(tag, k):
        px = tag_corners_px(tag)
        centre = px.mean(axis=0)
        inward = (centre - px) / np.linalg.norm(centre - px, axis=1, keepdims=True)
        px = px + shrink_px * inward + rng.normal(scale=noise_px, size=(4, 2))
        est = planar_pose(px / FOCAL_PX)
        depth = independent_errors(compose_hole(tag), TUBE_IN_CAM)[1]
        frac = np.clip((depth + 0.02) / 0.08, 0.0, 1.0)
        return tilt_bias(est, (bias_hover + (bias_deep - bias_hover) * frac) * DEG, direction_deg)
    return measure


def test_realistic_measurement():
    """实测的那种情况，8 个方向 × 3 组随机数。结果只打印；唯一的断言是每次都有明确的结束状态。"""
    rows = []
    variants = [("偏差 1.6 -> 0.69 度 + 0.07 像素噪声 + 内缩 0.38 像素", {}),
                ("只有噪声和内缩（不加倾角偏差）", dict(bias_hover=0.0, bias_deep=0.0)),
                ("只有随高度变的倾角偏差", dict(noise_px=0.0, shrink_px=0.0))]
    for name, kw in variants:
        runs = []
        for d in DIRECTIONS:
            for seed in range(3):
                rng = np.random.default_rng(100 * seed + d)
                log, out = run(TubeInsertController(params()), RACK, measure=realistic_measure(rng, d, **kw))
                assert out.status in ("done", "failed")
                runs.append(summarize(log, out))
        rows.append((name, runs))
    return rows


# ---------- 3. 延迟 ----------
def run_delayed(delay, jacobian_from="old", measure=None, rack=RACK, steps=3000, p=None):
    """传给 step 的码位姿和关节角都是 delay 帧之前的；指令当帧生效（下一步机械臂就按它走）。

    jacobian_from："old" 用旧关节角算雅可比（和码位姿、关节角配对），"current" 用当前关节角算。
    """
    ctrl = TubeInsertController(p if p is not None else params())
    q = taught_q()
    hist = []
    log = {k: [] for k in ("phase", "lateral", "depth", "tilt", "est_tilt", "margin_top", "margin_mid",
                           "descending")}
    out = None
    for k in range(steps):
        tag_true = rack.tag_in_cam(q)
        hist.append((tag_true if measure is None else measure(tag_true, k), q.copy()))
        tag_old, q_old = hist[max(0, len(hist) - 1 - delay)]
        J = camera_jacobian(q_old if jacobian_from == "old" else q)
        out = ctrl.step(tag_old, HOLE_IN_TAG, TUBE_IN_CAM, J, q_old, Q_MIN, Q_MAX, QD_MAX, DT)
        hole_true = compose_hole(tag_true)
        lat, depth, tilt, _ = world_errors(rack, q)
        top, mid = wall_margin(hole_true, TUBE_IN_CAM)
        for key, val in (("phase", out.phase), ("lateral", lat), ("depth", depth), ("tilt", tilt),
                         ("est_tilt", out.tilt), ("margin_top", top), ("margin_mid", mid),
                         ("descending", out.descending)):
            log[key].append(val)
        if out.status != "running":
            break
        q = q + out.qd * DT
    return log, out


def test_delay():
    """延迟 0、2、5 帧，雅可比用旧关节角或当前关节角。断言：延迟 2 帧时两种雅可比都插到位、余量 > 0.9 毫米。"""
    rows = []
    for delay in (0, 2, 5):
        for jf in ("old", "current"):
            if delay == 0 and jf == "current":
                continue
            log, out = run_delayed(delay, jf)
            s = summarize(log, out)
            ins = [k for k, ph in enumerate(log["phase"]) if ph == "insert"]
            s["lat_max_insert"] = max(log["lateral"][k] for k in ins) if ins else np.nan
            s["overshoot"] = max(log["depth"]) - 0.060
            rows.append((delay, jf, s))
            if delay <= 2:
                assert s["status"] == "done" and s["top"] > 0.9e-3 and s["mid"] > 0.9e-3
                assert abs(s["final_depth"] - 0.060) < 0.001 and s["final_lateral"] < 1e-4
    # 延迟 2 帧再叠加实测那种测量
    combo = []
    for d in DIRECTIONS[::2]:
        rng = np.random.default_rng(d)
        log, out = run_delayed(2, "old", measure=realistic_measure(rng, d))
        combo.append(summarize(log, out))
    return rows, combo


# ---------- 4. 现有的保护能不能发现 ----------
def test_which_guards_see_the_bias():
    """固定偏差 1.6 度、一路插到底：控制器自己估的 lateral、lateral_mouth、tilt 都远在门槛以内，
    所以 lateral_mouth / misaligned 这两条发现不了（现在的行为）。同时给出真实的孔口处偏差和管尖偏差作对比。

    jammed 和 contact_force 能不能发现，取决于真的碰到以后会怎样，假世界没有碰撞，这里只能验证
    “如果在余量变负的那个深度被挡住（人为设定），jammed 会触发并退回”。
    """
    p = params()
    b, d = 1.6, 0
    est = {"lat": [], "mouth": [], "tilt": []}
    ctrl = TubeInsertController(p)
    orig = ctrl.step

    def spy(*a, **kw):
        o = orig(*a, **kw)
        if o.phase == "insert":
            est["lat"].append(o.lateral)
            est["mouth"].append(o.lateral_mouth)
            est["tilt"].append(o.tilt)
        return o
    ctrl.step = spy
    log, out = run(ctrl, RACK, measure=lambda tag, k: tilt_bias(tag, b * DEG, d))
    s = summarize(log, out)
    assert out.status == "done" and out.reason == ""
    # 估的横向偏差最大的时候是刚进入下插那一帧（精对准门槛 0.5 毫米以内），之后继续收敛；从没到过暂停门槛
    assert max(est["lat"]) < p.insert_lat_pause and max(est["mouth"]) < p.insert_lat_pause
    assert max(est["tilt"]) < 0.1 * p.insert_tilt_pause and s["paused"] == 0
    deep = [m for m, dep in zip(est["mouth"], [log["depth"][k] for k in ins_all(log)]) if dep > 0.02]
    assert max(deep) < 0.05e-3, "插深以后估的孔口处偏差应当接近 0"
    ins = [k for k, ph in enumerate(log["phase"]) if ph == "insert"]
    true_tip = max(log["lateral"][k] for k in ins)
    # 在碰壁的深度人为挡住：jammed 触发
    log2, out2 = run(TubeInsertController(p), RACK, measure=lambda tag, k: tilt_bias(tag, b * DEG, d),
                     block_depth=s["hit_depth"])
    assert out2.status == "failed" and out2.reason == "jammed" and out2.retreated
    t_block = log2["blocked"].index(True)
    t_stop = log2["phase"].index("retreat")
    return dict(est_lat=max(est["lat"]), est_mouth=max(est["mouth"]), est_tilt=max(est["tilt"]), est_deep=max(deep),
                true_tip=true_tip, true_tilt=s["tilt_max"], hit_depth=s["hit_depth"], mid=s["mid"],
                jam_delay=(t_stop - t_block) * DT, jam_reason=out2.reason)


def ins_all(log):
    return [k for k, ph in enumerate(log["phase"]) if ph == "insert"]


def fmt_outcomes(runs):
    c = {}
    for r in runs:
        key = "done" if r["status"] == "done" else r["reason"]
        c[key] = c.get(key, 0) + 1
    return "，".join(f"{k} {v}" for k, v in sorted(c.items()))


def mm(x):
    return "  无  " if np.isnan(x) else f"{x * 1000:6.2f}"


if __name__ == "__main__":
    print("[1] 固定倾角偏差（8 个方向；参数：插深 60 毫米，暂停 0.6、退回 0.8 毫米；余量和碰壁深度取 8 个方向里最差的）")
    print("    偏差(度)  结束状态     进入下插  进入时真实倾角  下插中真实倾角最大  控制器估的倾角最大  顶板余量  隔板余量  碰壁深度  哪块板  进入时真实横向")
    table = test_fixed_tilt_bias_sweep()
    for b, rows in table.items():
        hits = [r for r in rows if not np.isnan(r["hit_depth"])]
        first = min(hits, key=lambda r: r["hit_depth"]) if hits else None
        print(f"    {b:6.2f}    {fmt_outcomes(rows):<10}  {sum(r['entered'] for r in rows)}/8     "
              f"{np.mean([r['tilt_entry'] for r in rows]) / DEG:8.3f} 度   {max(r['tilt_max'] for r in rows) / DEG:10.3f} 度     "
              f"{max(r['est_tilt_max'] for r in rows) / DEG:10.4f} 度    {mm(min(r['top'] for r in rows))}    "
              f"{mm(min(r['mid'] for r in rows))}   {mm(first['hit_depth']) if first else '  无  '}   "
              f"{first['hit_plate'] if first else '无':<4}  {mm(max(r['lat_entry'] for r in rows))}")
    print("    （单位：余量、深度、横向都是毫米；负的余量 = 真的有碰撞时已经碰到孔壁）")
    print("    偏差 1.6 度，各方向：")
    for d, r in zip(DIRECTIONS, table[1.6]):
        print(f"      方向 {d:3d} 度：{r['status']} {r['reason']}，{r['t_total']:.2f} 秒，顶板 {mm(r['top'])}，隔板 {mm(r['mid'])}，"
              f"碰壁深度 {mm(r['hit_depth'])}，最后真实深度 {mm(r['final_depth'])}，最后管尖真实横向 {mm(r['final_lateral'])}")
    lo, hi, geo = test_bias_where_margin_turns_negative()
    print(f"[1] 真实余量变成负数的偏差：在 {lo:.3f} 到 {hi:.3f} 度之间（8 个方向里最差的）；"
          f"几何估计 arctan(1 毫米 / 隔板下沿深 40 毫米) = {geo:.3f} 度")

    print("[2] 更接近实测的测量（8 个方向 × 3 组随机数 = 24 次）：")
    for name, runs in test_realistic_measurement():
        ent = [r for r in runs if r["entered"]]
        neg = sum(1 for r in runs if min(r["top"], r["mid"]) < 0)
        line = f"    {name}：{fmt_outcomes(runs)}；进入下插 {len(ent)}/24"
        if ent:
            hits = [r["hit_depth"] for r in runs if not np.isnan(r["hit_depth"])]
            line += (f"；进入时真实倾角 {np.mean([r['tilt_entry'] for r in ent]) / DEG:.2f}（最大 "
                     f"{max(r['tilt_entry'] for r in ent) / DEG:.2f}）度，下插中最大 {max(r['tilt_max'] for r in ent) / DEG:.2f} 度，"
                     f"结束时 {np.mean([r['tilt_end'] for r in ent]) / DEG:.2f} 度；控制器估的倾角最大 "
                     f"{max(r['est_tilt_max'] for r in ent) / DEG:.2f} 度；最差余量 顶板 {mm(min(r['top'] for r in runs))}、"
                     f"隔板 {mm(min(r['mid'] for r in runs))} 毫米；余量为负的 {neg} 次"
                     + (f"，碰壁深度 {min(hits) * 1000:.1f} ~ {max(hits) * 1000:.1f} 毫米" if hits else "")
                     + f"；平均暂停 {np.mean([r['paused'] for r in ent]):.1f} 秒；最后真实深度 "
                     f"{min(r['final_depth'] for r in ent) * 1000:.1f} ~ {max(r['final_depth'] for r in ent) * 1000:.1f} 毫米")
        print(line)

    rows, combo = test_delay()
    print("[3] 延迟（码位姿、关节角是 N 帧之前的，指令当帧生效；测量用真值）：")
    for delay, jf, s in rows:
        print(f"    延迟 {delay} 帧，雅可比用{'旧' if jf == 'old' else '当前'}关节角：{s['status']} {s['reason']}，{s['t_total']:.2f} 秒，"
              f"最终深度 {mm(s['final_depth'])}、横向 {s['final_lateral'] * 1000:.4f} 毫米，深度最多超过目标 {s['overshoot'] * 1000:+.3f} 毫米，"
              f"下插中真实横向最大 {s['lat_max_insert'] * 1000:.4f} 毫米，余量 顶板 {mm(s['top'])}、隔板 {mm(s['mid'])}")
    print(f"    延迟 2 帧 + 第 [2] 组第一种测量（4 个方向）：{fmt_outcomes(combo)}；最差余量 顶板 {mm(min(r['top'] for r in combo))}、"
          f"隔板 {mm(min(r['mid'] for r in combo))} 毫米")

    g = test_which_guards_see_the_bias()
    print(f"[4] 固定偏差 1.6 度一路插到底时，控制器自己估的：管尖横向最大 {g['est_lat'] * 1000:.3f} 毫米，孔口处横向最大 "
          f"{g['est_mouth'] * 1000:.3f} 毫米（都出现在刚进入下插那一帧；管尖进孔 20 毫米以后估的孔口处横向最大 {g['est_deep'] * 1000:.4f} 毫米），倾角最大 {g['est_tilt'] / DEG:.4f} 度（暂停门槛 0.6 毫米 / 1.5 度）；"
          f"真实的：倾角 {g['true_tilt'] / DEG:.2f} 度，管尖横向最大 {g['true_tip'] * 1000:.2f} 毫米，隔板处余量 {mm(g['mid'])} 毫米，"
          f"在深 {mm(g['hit_depth'])} 毫米处余量变负")
    print(f"[4] 人为在这个深度把机械臂挡住（假世界没有碰撞，这是设定）：{g['jam_delay']:.2f} 秒后 {g['jam_reason']} 并退回")
    print("tube_insert 偏差和延迟的核对通过")
