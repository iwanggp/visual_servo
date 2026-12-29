"""把闭环各批次的结果（output/tube_insert/closed_loop/*.json）汇总成表和图。不需要 Isaac Sim。

运行（在项目根目录）：
    PY=/home/wanggp/wanggp/project/g1_isaacsim/.venv-isaacsim6/bin/python
    $PY sim/tube_insert/report_closed_loop.py                      # 现在这一轮的结果
    $PY sim/tube_insert/report_closed_loop.py --dir 诊断_滞后1帧     # 别的子目录里的结果（缺哪个批次就跳过哪个）
输出：屏幕上的表（同时存到那个目录下的 report.txt）、闭环对比.png、暴露毛病.png

“改之前”指算法 64fce3e 那一轮，结果在 output/tube_insert/closed_loop/算法64fce3e/。
成功次数后面方括号里的是 95% 置信区间（Clopper-Pearson）：次数少的时候区间很宽，相邻两档的差别多数分不出来。
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as c  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "output" / "tube_insert" / "closed_loop"
parser = argparse.ArgumentParser()
parser.add_argument("--dir", default="", help="结果所在的子目录（空 = 现在这一轮）")
args = parser.parse_args()
OUT = BASE / args.dir
OLD = BASE / "算法64fce3e"
OLD_NAME = "64fce3e"
MODE = {"none": "不用视觉", "free": "视觉·自由解", "plane": "视觉·平面解"}
COLOR = {"none": "#888888", "free": "#D9622B", "plane": "#2A7DE1"}
CAT = {"clean": "成功(无接触)", "brief_contact": "成功(短暂接触)", "done_but_bad": "报done但不合格", "failed": "报failed"}
CHECK = {"depth": "深度", "tilt": "倾角", "force": "力超门槛", "time": "超时", "clearance": "余量为负", "no_sustained_contact": "持续接触"}
# 自由解在以前各批里的成功次数（都是 20 次；种子、算法、谁跑的各不相同），画图时标出范围用
FREE_HISTORY = [("06267b3 种子20261230", 6), ("64fce3e 种子20270101", 10), ("审查重跑 种子20270101", 9), ("审查 种子20261231", 5)]
DT = c.CONTROL_DT
lines = []
_cache = {}


def say(text=""):
    print(text); lines.append(text)


def load_file(name, folder=None):
    path = (folder or OUT) / f"{name}.json"
    if path not in _cache:
        _cache[path] = json.loads(path.read_text()) if path.exists() else None
    return _cache[path]


def load(name, folder=None):
    data = load_file(name, folder)
    if data is None:
        return None
    for t in data["trials"]:
        t["result"]["batch_name"] = name
    return data["trials"]


def ci(k, n):
    """Clopper-Pearson 95% 置信区间。"""
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lo, hi


def rate(k, n):
    lo, hi = ci(k, n)
    return f"{k}/{n} [{lo * 100:.0f}%~{hi * 100:.0f}%]"


def ok(r):
    return r["category"] in ("clean", "brief_contact")


def why(r):
    if r["category"] == "failed":
        return r["reason"] or "超时未结束"
    if r["category"] == "done_but_bad":
        return "done，但" + "、".join(CHECK.get(k, k) for k, v in r["checks"].items() if not v and k != "status_done")
    return ""


def cat_text(rs):
    cats = Counter(r["category"] for r in rs)
    reasons = Counter(why(r) for r in rs if not ok(r))
    return (f"成功 {rate(cats['clean'] + cats['brief_contact'], len(rs))}（无接触 {cats['clean']}，短暂接触 {cats['brief_contact']}），"
            f"报 done 但不合格 {cats['done_but_bad']}，报 failed {cats['failed']}" + ("；原因：" + "；".join(f"{k} {v} 次" for k, v in reasons.items()) if reasons else ""))


def fmt(v, spec=".2f"):
    return format(v, spec) if v is not None else "—"


def setting_key(r):
    """同一种设定（同一档、同一方向、同一种架子偏差）的标识，用来和改之前逐次配对。"""
    return (r["mode"], r["label"].replace("甲 ", "").replace("乙 ", ""), tuple(np.round(r["offset"], 9)), r["handeye_rot_deg"], r["handeye_rot_dir"],
            r["handeye_trans_mm"], r["handeye_trans_dir"], r["rack_tilt_deg"], r["rack_tilt_dir"], r.get("tube_calib", "derived"),
            r["extra_delay"], r["pair_correct"], r["corner_noise_px"], r.get("noise_seed"), str(r["hide"]), bool(r.get("turned")), tuple(r["hole"]))


# ---------------------------------------------------------------- 各种统计
def trigger_and_retreat_force(t):
    """（触发那一刻的撞击力, 退回途中的力）。触发那一刻 = 退回前最后一帧和退回的头两帧里最大的；退回途中 = 退回第 3 帧起。"""
    log = t["log"]
    idx = [i for i, ph in enumerate(log["phase"]) if ph == "retreat"]
    if not idx:
        return None
    f = log["force"]
    return max(f[max(idx[0] - 1, 0):idx[0] + 2]), max(f[idx[0] + 2:idx[-1] + 1], default=0.0)


def net_descent(depth_mm, a, b, n):
    """帧 a..b 之间，所有长 n 帧的窗口里真实深度的净增加量（毫米）的最小、最大。窗口放不下时返回 None。"""
    if b - a < n:
        return None
    w = np.asarray(depth_mm[a + n:b + 1]) - np.asarray(depth_mm[a:b + 1 - n])
    return float(w.min()), float(w.max())


def win_text(depth_mm, a, b):
    out = []
    for sec in (0.5, 1.0, 2.0):
        w = net_descent(depth_mm, a, b, round(sec / DT))
        out.append(f"{sec:g}秒 {w[0]:+.2f}~{w[1]:+.2f}" if w else f"{sec:g}秒 —")
    return "，".join(out)


def pause_stats(t):
    """下插阶段里横向暂停的情况。返回 None（没有暂停记录或没暂停过）或一个字典。"""
    log = t["log"]
    if "paused" not in log:
        return None
    ins = [i for i, ph in enumerate(log["phase"]) if ph == "insert"]
    if not ins:
        return None
    p = np.array(log["paused"])[ins[0]:ins[-1] + 1]
    if not p.any():
        return None
    depth = np.array(log["depth_truth"]) * 1000
    runs, cur = [], 0
    for v in p:
        cur = cur + 1 if v else 0
        runs.append(cur)
    first = ins[0] + int(np.argmax(p)); last = ins[0] + int(len(p) - 1 - np.argmax(p[::-1]))
    # 暂停期间的净下降量：只看“窗口里每一帧都在暂停”的那些窗口；另外给从第一次暂停到最后一次暂停这一整段里的窗口
    full = {}
    for sec in (0.5, 1.0, 2.0):
        n = round(sec / DT)
        vals = [depth[ins[0] + i] - depth[ins[0] + i - n] for i in range(n, len(p)) if runs[i] >= n and runs[i - n] >= 1]
        full[sec] = (min(vals), max(vals)) if vals else None
    return {"frames": int(p.sum()), "longest": int(max(runs)), "segments": int(np.sum(np.diff(np.r_[0, p.astype(int)]) == 1)),
            "depth_first": float(depth[first]), "depth_last": float(depth[last]), "span": (first, last), "full": full,
            "span_text": win_text(depth, first, last)}


def all_trials():
    out = []
    for path in sorted(OUT.glob("*.json")):
        if "滞后不合格" in path.name or path.stem.startswith(("smoke", "tune")):
            continue
        out += load(path.stem) or []
    return out


# ---------------------------------------------------------------- 表
def main_tables(name, title):
    trials = load(name)
    if trials is None:
        return None
    say(f"\n===== {title}（{name}.json，{len(trials)} 次）=====")
    say("编号 做法 | 架子偏差(毫米,毫米,度) | 分类 | 控制器状态/原因 | 用时(秒) | 下插前真实横向(毫米)/倾角(度) | 最终进孔(毫米) | 最终倾角(度) | 最大接触力(牛) | 最长连续接触(帧) | 最小余量(毫米)")
    for t in trials:
        r = t["result"]; e = r["insert_entry"]
        say(f"{r['label']:>3s} {MODE[r['mode']]} | ({r['offset'][0] * 1000:+6.1f},{r['offset'][1] * 1000:+6.1f},{np.degrees(r['offset'][2]):+5.1f}) | "
            f"{CAT[r['category']]} | {r['status']} {why(r) if r['category'] != 'clean' else ''} | {r['time_s']:.1f} | "
            + (f"{e['lateral_mm']:.2f} / {e['tilt_deg']:.2f}" if e else "没有进入下插") +
            f" | {r['final_depth_mm']:.2f} | {r['final_tilt_deg']:.2f} | {r['max_force_N']:.2f} | {r.get('longest_contact_frames', '—')} | {fmt(r.get('min_clearance_mm'))}")
    say("")
    for mode in ("none", "free", "plane"):
        rs = [t["result"] for t in trials if t["result"]["mode"] == mode]
        if not rs:
            continue
        say(f"{MODE[mode]}：{len(rs)} 次，{cat_text(rs)}")
        okr = [r for r in rs if ok(r)]
        ent = [r["insert_entry"] for r in rs if r["insert_entry"]]
        if okr:
            say(f"    成功的：用时 {np.mean([r['time_s'] for r in okr]):.1f} 秒（{min(r['time_s'] for r in okr):.1f} ~ {max(r['time_s'] for r in okr):.1f}），"
                f"最终进孔 {min(r['final_depth_mm'] for r in okr):.2f} ~ {max(r['final_depth_mm'] for r in okr):.2f} 毫米，"
                f"最终倾角最大 {max(r['final_tilt_deg'] for r in okr):.2f} 度，最大接触力 {max(r['max_force_N'] for r in okr):.2f} 牛，"
                f"最小余量 {min(r['min_clearance_mm'] for r in okr):.2f} 毫米")
        if ent:
            say(f"    进入下插的 {len(ent)} 次：下插前真实横向误差 {np.mean([e['lateral_mm'] for e in ent]):.2f} 毫米（最大 {max(e['lateral_mm'] for e in ent):.2f}），"
                f"真实倾角 {np.mean([e['tilt_deg'] for e in ent]):.2f} 度（最大 {max(e['tilt_deg'] for e in ent):.2f}）")
        sig = [r["sigma_min_min"] for r in rs if r["sigma_min_min"]]
        if sig:
            say(f"    sigma_min：各次的最小值在 {min(sig):.3f} ~ {max(sig):.3f}（门槛 0.05）")
    return trials


def sweep_table(names, title, modes=("free", "plane"), split=None):
    """names：一个或几个批次名，合在一起按档位数。split：把一个批次按这个函数分成几个系列（延迟按配对正确/没改分）。"""
    names = [names] if isinstance(names, str) else list(names)
    trials, seen = [], set()
    for n in names:
        for t in (load(n) or []):
            key = setting_key(t["result"])
            if key not in seen:          # 补测批次里和原批次设定完全一样的只算一次
                seen.add(key); trials.append(t)
    if not trials:
        return None
    say(f"\n===== {title}（{'、'.join(n + '.json' for n in names if load(n))}，{len(trials)} 次）=====")
    for t in trials:
        r = t["result"]
        r["level"] = r["label"].replace("甲 ", "").replace("乙 ", "")
        r["series"] = split(r) if split else r["mode"]
        if split:
            r["level"] = re.sub(r" 配对(正确|没改)| 加 [\d.]+ 像素", "", r["level"])
    levels = list(dict.fromkeys(t["result"]["level"] for t in trials))
    if all(re.match(r"\+?[\d.]+", lv) for lv in levels):
        levels.sort(key=lambda lv: (not re.fullmatch(r"\+?[\d.]+\D{0,3}", lv), float(re.match(r"\+?([\d.]+)", lv).group(1)), lv))
    series = list(dict.fromkeys(t["result"]["series"] for t in trials)) if split else [m for m in modes]
    table = {}
    for lv in levels:
        for s in series:
            ts = [t for t in trials if t["result"]["level"] == lv and t["result"]["series"] == s]
            rs = [t["result"] for t in ts]
            if not rs:
                continue
            table[(lv, s)] = (len(rs), sum(ok(r) for r in rs), sum(r["category"] == "done_but_bad" for r in rs))
            say(f"{lv:22s} {MODE.get(s, s):10s} {len(rs)} 次：{cat_text(rs)}")
            say("        各次：" + "  ".join(f"[{CAT[r['category']]} 进孔 {r['final_depth_mm']:.1f} 倾角 {r['final_tilt_deg']:.2f}° 力 {r['max_force_N']:.1f}牛 余量 {fmt(r.get('min_clearance_mm'))}]" for r in rs))
            ent = [r["insert_entry"] for r in rs if r["insert_entry"]]
            if ent:
                say(f"        进入下插的 {len(ent)} 次：下插前真实横向 {min(e['lateral_mm'] for e in ent):.2f} ~ {max(e['lateral_mm'] for e in ent):.2f} 毫米，"
                    f"真实倾角 {min(e['tilt_deg'] for e in ent):.2f} ~ {max(e['tilt_deg'] for e in ent):.2f} 度")
    return levels, series, table


def pairwise(new_name, old_name, title, new_filter=lambda r: True, old_filter=lambda r: True):
    """同样的设定，改之前和改之后逐次配对比较。返回配对上的 (旧, 新) 列表。"""
    new, old = load(new_name), load(old_name, OLD)
    if not new or not old:
        return []
    old_by = {}
    for t in old:
        if old_filter(t["result"]):
            old_by.setdefault(setting_key(t["result"]), t["result"])
    pairs = [(old_by[setting_key(t["result"])], t["result"]) for t in new if new_filter(t["result"]) and setting_key(t["result"]) in old_by]
    if not pairs:
        return []
    trans = Counter((CAT[a["category"]] if ok(a) else why(a), CAT[b["category"]] if ok(b) else why(b)) for a, b in pairs)
    worse = [(a, b) for a, b in pairs if ok(a) and not ok(b)]
    better = [(a, b) for a, b in pairs if not ok(a) and ok(b)]
    dd = [b["final_depth_mm"] - a["final_depth_mm"] for a, b in pairs if ok(a) and ok(b)]
    say(f"\n{title}（{new_name}.json 对 {OLD_NAME} 的 {old_name}.json，配对上 {len(pairs)} 次）")
    say(f"  改之前成功 {rate(sum(ok(a) for a, _ in pairs), len(pairs))} -> 改之后成功 {rate(sum(ok(b) for _, b in pairs), len(pairs))}；"
        f"以前成功现在不成功 {len(worse)} 次，以前不成功现在成功 {len(better)} 次"
        + (f"；两边都成功的 {len(dd)} 次最终深度变化 {min(dd):+.2f} ~ {max(dd):+.2f} 毫米" if dd else ""))
    for (a, b), n in sorted(trans.items(), key=lambda kv: -kv[1]):
        say(f"    {a}  ->  {b}：{n} 次")
    for a, b in worse:
        say(f"    变差：{b['label']} 偏差 ({b['offset'][0] * 1000:+.0f},{b['offset'][1] * 1000:+.0f},{np.degrees(b['offset'][2]):+.1f}) 以前 {CAT[a['category']]}（进孔 {a['final_depth_mm']:.1f}）"
            f" -> 现在 {why(b)}（进孔 {b['final_depth_mm']:.1f}，最大力 {b['max_force_N']:.2f} 牛）")
    return pairs


def lag_table():
    say("\n===== 每个批次开头和结尾的滞后抽查（不经过控制器；合格 = 平均离 1 帧不到 0.1 且每一帧都是 1 帧）=====")
    bad = []
    for path in sorted(OUT.glob("*.json")):
        data = load_file(path.stem)
        lc = data.get("lag_check") if isinstance(data, dict) else None
        if not lc:
            continue
        s, e = lc["start"], lc["end"]
        verdict = "合格" if lc["ok"] else "不判（旧办法：不等待、按 1.5 帧配）" if lc["ok"] is None else "不合格"
        say(f"{path.stem:32s} 配对 {data['image_lag_frames']:g} 帧，等待 {data.get('render_min_gap_s', 0) * 1000:g} 毫秒 | 开头 {s['mean_frames']:.2f} 帧 {s['hist_0_to_5']}（每帧 {s['ms_per_frame']:.0f} 毫秒）"
            f" | 结尾 {e['mean_frames']:.2f} 帧 {e['hist_0_to_5']}（每帧 {e['ms_per_frame']:.0f} 毫秒） | {verdict}")
        if "滞后不合格" in path.name or lc["ok"] is False:
            bad.append(path.stem)
    say(f"滞后抽查不合格的结果文件：{'、'.join(bad) if bad else '没有'}")


def focus(trials):
    say("\n\n##### 全部批次合在一起看（不含冒烟和调参）：" + f"{len(trials)} 次 #####")
    rs = [t["result"] for t in trials]
    # 1. jammed：没有碰到东西却报 jammed 的是误报
    jam = [t for t in trials if t["result"]["reason"] == "jammed"]
    false_jam = [t for t in jam if t["result"]["max_force_before_fail_N"] < c.CONTACT_TOUCH]
    say(f"\n【报 jammed 的】共 {len(jam)} 次；其中停下之前全程没有接触（最大力 < {c.CONTACT_TOUCH} 牛）的误报 {len(false_jam)} 次")
    for t in jam:
        r = t["result"]
        say(f"    {'误报' if t in false_jam else '有接触'}：{r['batch_name']} {MODE[r['mode']]} {r['label']} 偏差 ({r['offset'][0] * 1000:+.0f},{r['offset'][1] * 1000:+.0f},{np.degrees(r['offset'][2]):+.1f})"
            f" 停下时刻 {fmt(r.get('fail_t'))} 秒，停下前最深 {r['depth_at_fail_mm']:.1f} 毫米，停下前最大力 {r['max_force_before_fail_N']:.2f} 牛")
    # 1b. no_progress：真实位置没问题（没有接触）却因为暂停太久被退回的，算误触发
    nop = [t for t in trials if t["result"]["reason"] == "no_progress"]
    false_nop = [t for t in nop if t["result"]["max_force_before_fail_N"] < c.CONTACT_TOUCH]
    say(f"\n【报 no_progress 的】共 {len(nop)} 次；其中停下之前全程没有接触的（真实位置没碰到东西，只是没有进度）{len(false_nop)} 次")
    for t in nop:
        r, log = t["result"], t["log"]
        ps = pause_stats(t) or {"frames": 0, "longest": 0}
        i = max(i for i, ph in enumerate(log["phase"]) if ph == "insert")
        say(f"    {'没有接触' if t in false_nop else '有接触'}：{r['batch_name']} {MODE[r['mode']]} {r['label']} 偏差 ({r['offset'][0] * 1000:+.0f},{r['offset'][1] * 1000:+.0f},{np.degrees(r['offset'][2]):+.1f})"
            f" 停下时刻 {fmt(r.get('fail_t'))} 秒，首次接触到停下 {fmt(r['fail_t'] - r['first_contact_t'] if r['first_contact_t'] is not None else None)} 秒，"
            f"停下时真实深度 {log['depth_truth'][i] * 1000:.1f} 毫米、真实横向 {log['lat_truth'][i] * 1000:.2f} 毫米、估计横向 {log['lat_est'][i] * 1000:.2f} 毫米，"
            f"停下前最大力 {r['max_force_before_fail_N']:.2f} 牛，暂停共 {ps['frames'] * DT:.2f} 秒（最长一段 {ps['longest'] * DT:.2f} 秒）")
    nf = [t["result"] for t in trials if t["result"].get("no_force") and t["result"]["first_contact_t"] is not None]
    if nf:
        say(f"\n【不给力信号、碰到了东西的】{len(nf)} 次：停下前的最大力 {min(r['max_force_before_fail_N'] for r in nf):.2f} ~ {max(r['max_force_before_fail_N'] for r in nf):.2f} 牛"
            f"（中位 {np.median([r['max_force_before_fail_N'] for r in nf]):.2f}）；首次接触到停下 "
            f"{min(r['fail_t'] - r['first_contact_t'] for r in nf if r['fail_t']):.2f} ~ {max(r['fail_t'] - r['first_contact_t'] for r in nf if r['fail_t']):.2f} 秒；"
            + "；".join(f"{k} {v} 次" for k, v in Counter(r["reason"] for r in nf).most_common()))
    # 2. 报 done 但不合格
    bad = [r for r in rs if r["category"] == "done_but_bad"]
    kinds = Counter(("只有" if sum(not v for v in r["checks"].values()) == 1 else "") + "、".join(CHECK.get(k, k) for k, v in r["checks"].items() if not v) for r in bad)
    say(f"\n【报 done 但按真值不合格的】共 {len(bad)} 次：" + ("；".join(f"{k} {v} 次" for k, v in kinds.items()) if bad else "没有")
        + f"（改之前 {OLD_NAME} 那一轮 417 次里有 38 次：只有倾角 33，只有深度 3，插进隔壁孔 2）")
    for (bn, k), n in sorted(Counter((r["batch_name"], "、".join(CHECK.get(k, k) for k, v in r["checks"].items() if not v)) for r in bad).items()):
        say(f"    {bn}：{k} {n} 次")
    say(f"    其中全程没有接触的 {sum(r['max_force_N'] < c.CONTACT_TOUCH for r in bad)} 次")
    # 3. 退回
    ret = [t for t in trials if t["result"].get("retreat_frames")]
    if ret:
        okc = [t for t in ret if t["result"]["retreated"]]
        tf = [trigger_and_retreat_force(t) for t in ret]
        say(f"\n【失败后退回的】共 {len(ret)} 次：退到孔口上方（retreated=True）{len(okc)} 次，没退到位 {len(ret) - len(okc)} 次；"
            f"退完后管尖在孔口上方 {min(-t['result']['final_depth_mm'] for t in ret):.1f} ~ {max(-t['result']['final_depth_mm'] for t in ret):.1f} 毫米")
        say(f"    触发那一刻的撞击力（退回前最后一帧和退回头两帧）：最大 {max(v[0] for v in tf):.2f} 牛，中位 {np.median([v[0] for v in tf]):.2f} 牛")
        say(f"    退回途中的力（退回第 3 帧起）：最大 {max(v[1] for v in tf):.2f} 牛，中位 {np.median([v[1] for v in tf]):.2f} 牛；超过 {c.CONTACT_TOUCH} 牛的 {sum(v[1] > c.CONTACT_TOUCH for v in tf)} 次")
        by = Counter(t["result"]["reason"] for t in ret)
        say("    按原因：" + "；".join(f"{k} {v} 次" for k, v in by.most_common()))
        for t in ret:
            r = t["result"]
            if not r["retreated"]:
                say(f"    没退到位：{r['batch_name']} {MODE[r['mode']]} {r['label']} 原因 {r['reason']}，停在进孔 {r['final_depth_mm']:.1f} 毫米")
    # 4. 没报原因就结束的 / 其他失败原因
    say("\n【失败原因合计】" + "；".join(f"{k} {v} 次" for k, v in Counter(r["reason"] or "（超时未结束）" for r in rs if r["category"] == "failed").most_common()))
    # 5. 限速、限位
    if "scale_min" in rs[0]:
        low = [r for r in rs if r["scale_lt1_frames"]]
        say(f"\n【限速 / 限位缩放】算法每步的 scale 小于 1 的试验 {len(low)} 次（共 {len(rs)} 次）；scale 最小 {min(r['scale_min'] for r in rs):.3f}；"
            f"出现过的限制类型：{sorted({k for r in low for k in r['limit_kinds']}) or '无'}；报 joint_limit / singular 的 {sum(r['reason'] in ('joint_limit', 'singular') for r in rs)} 次")
        sig = [r["sigma_min_min"] for r in rs if r["sigma_min_min"]]
        say(f"    sigma_min 最小 {min(sig):.3f}（门槛 0.05）")
    # 6. 下插中暂停过、最后仍插好的
    ps = [(t, pause_stats(t)) for t in trials if "paused" in t["log"]]
    okp = [(t, p) for t, p in ps if p and ok(t["result"])]
    n_ok = sum(ok(t["result"]) for t, _ in ps)
    say(f"\n【下插中出现过横向暂停、最后仍插好的】{len(okp)} 次（成功的共 {n_ok} 次；另有暂停过但没成功的 {sum(1 for t, p in ps if p and not ok(t['result']))} 次）")
    allp = [(t, p) for t, p in ps if p]
    if allp:
        t, p = max(allp, key=lambda tp: tp[1]["longest"])
        say(f"    所有试验里最长的一段连续暂停：{p['longest'] * DT:.2f} 秒（{t['result']['batch_name']} {t['result']['label']}，结果 {t['result']['reason'] or t['result']['category']}）；"
            f"最后插好的试验里最长 {max((p['longest'] for t, p in okp), default=0) * DT:.2f} 秒")
        long_ = [(t, p) for t, p in allp if p["longest"] * DT >= 1.0]
        say(f"    连续暂停达到 1 秒以上的 {len(long_)} 次：" + "；".join(f"{t['result']['batch_name']} {t['result']['label']} {p['longest'] * DT:.2f} 秒 -> {t['result']['reason'] or CAT[t['result']['category']]}" for t, p in long_[:60]))
    if okp:
        say(f"    暂停总时长 {min(p['frames'] for _, p in okp) * DT:.2f} ~ {max(p['frames'] for _, p in okp) * DT:.2f} 秒，最长一段 {max(p['longest'] for _, p in okp) * DT:.2f} 秒，"
            f"暂停段数最多 {max(p['segments'] for _, p in okp)}")
        for sec in (0.5, 1.0, 2.0):
            vals = [p["full"][sec] for _, p in okp if p["full"][sec]]
            say(f"    整个窗口都在暂停的 {sec:g} 秒窗口：" + (f"{len(vals)} 次试验里有，净下降 {min(v[0] for v in vals):+.3f} ~ {max(v[1] for v in vals):+.3f} 毫米" if vals else "没有这么长的暂停"))
        for t, p in sorted(okp, key=lambda tp: -tp[1]["frames"])[:40]:
            r = t["result"]
            say(f"    {r['batch_name']} {MODE[r['mode']]} {r['label']}：暂停 {p['frames'] * DT:.2f} 秒（{p['segments']} 段，最长 {p['longest'] * DT:.2f} 秒），深度 {p['depth_first']:.1f}~{p['depth_last']:.1f} 毫米之间；"
                f"从第一次暂停到最后一次暂停这段的净下降：{p['span_text']}")
    # 没有暂停的成功插入：整个下插阶段的窗口净下降量（给卡住判断定门槛作对照）
    clean = []
    for t, p in ps:
        if p is None and ok(t["result"]) and t["result"]["mode"] == "plane":
            ins = [i for i, ph in enumerate(t["log"]["phase"]) if ph == "insert"]
            d = np.array(t["log"]["depth_truth"]) * 1000
            clean.append([net_descent(d, ins[0], ins[-1], round(s / DT)) for s in (0.5, 1.0, 2.0)])
    if clean:
        say(f"    对照：没有暂停的成功插入（平面解 {len(clean)} 次），整个下插阶段（含开头和末尾减速）里窗口净下降的最小值："
            + "，".join(f"{s:g}秒 {min(v[i][0] for v in clean if v[i]):.2f} 毫米" for i, s in enumerate((0.5, 1.0, 2.0))))


def jam_real_table(name="jam_real"):
    trials = load(name)
    if not trials:
        return
    say(f"\n===== 真实接触下的保护：给控制器的孔位写错 2 毫米（{name}.json）=====")
    say("方向 | 力信号 | 结果 | 首次接触到停下(秒) | 停下前最大力(牛) | 退到孔口上方(毫米) | 下降指令帧/暂停帧 | 判断时 实际÷指令 的最小值 | 接触 1 秒之后的净下降（毫米）")
    for t in trials:
        r, log = t["result"], t["log"]
        if not r["target_err_mm"]:
            continue
        ins = [i for i, ph in enumerate(log["phase"]) if ph == "insert"]
        fc = next((i for i, f in enumerate(log["force"]) if f >= c.CONTACT_TOUCH), None)
        seg = slice(fc, ins[-1] + 1) if fc is not None and ins else slice(0, 0)
        cmd = [v for v in log["axial_cmd"][seg]]
        n_cmd = sum(v is not None and v > 1e-9 for v in cmd)
        ratio = [a / b for n, b, a in zip(log["jam_n"][seg], log["jam_cmd_sum"][seg], log["jam_act_sum"][seg]) if n >= 25 and b > 1e-3]
        d = np.array(log["depth_truth"]) * 1000
        say(f"{r['target_err_dir']:3.0f}° | {'不给' if r['no_force'] else '给'} | {r['reason']} | "
            f"{fmt(r['fail_t'] - r['first_contact_t'] if r['first_contact_t'] is not None and r['fail_t'] is not None else None)} | {r['max_force_before_fail_N']:.2f} | "
            f"{-r['final_depth_mm']:.1f}（retreated={r['retreated']}） | {n_cmd}/{len(cmd) - n_cmd} | {fmt(min(ratio) if ratio else None)} | "
            + (win_text(d, fc + 50, ins[-1]) if fc is not None and ins and ins[-1] - fc > 75 else "接触段太短"))
    for nf in (True, False):
        rs = [t["result"] for t in trials if t["result"]["target_err_mm"] and t["result"]["no_force"] == nf]
        say(f"{'不给力信号' if nf else '给力信号'} {len(rs)} 次：" + "；".join(f"{k} {v} 次" for k, v in Counter(r["reason"] for r in rs).most_common())
            + f"；都退到孔口上方：{all(r['retreated'] for r in rs)}")
    normal = [t["result"] for t in trials if not t["result"]["target_err_mm"]]
    if normal:
        say(f"同样的架子偏差、孔位没写错 {len(normal)} 次：{cat_text(normal)}")


SWEEPS = [
    ("handeye_rot", ("handeye_rot", "handeye_rot_fine"), "手眼转角偏差·甲（管的位置由手眼推出来，跟着错）", "手眼转角·甲", None),
    ("handeye_rot_direct", "handeye_rot_direct", "手眼转角偏差·乙（管的位置直接标定，是准的）", "手眼转角·乙", None),
    ("handeye_trans", ("handeye_trans", "handeye_trans_fine"), "手眼平移偏差·甲", "手眼平移·甲", None),
    ("handeye_trans_direct", "handeye_trans_direct", "手眼平移偏差·乙", "手眼平移·乙", None),
    ("rack_tilt", ("rack_tilt", "rack_tilt_more"), "架子倾斜（控制器不知道）", "架子倾斜", None),
    ("combined", "combined", "手眼转角偏差（甲）和架子倾斜叠加（平面解）", "手眼转角 + 架子倾斜", None),
    ("noise", "noise", "在检测到的角点上再加高斯噪声", "角点加噪声", None),
    ("delay", ("delay", "delay_more"), "图像再多延迟几帧（平面解）", "图像多延迟（平面解）", lambda r: "关节角配对正确" if r["pair_correct"] else "关节角配对没改"),
    ("delay_noise", "delay_noise", "图像多延迟（配对正确）再加角点噪声（平面解）", "多延迟 + 角点噪声（平面解，配对正确）", lambda r: f"噪声 {r['corner_noise_px']:g} 像素"),
    ("occlusion", "occlusion", "码被挡住 / 出视野", "码被挡", None),
]
SERIES_COLOR = {"free": COLOR["free"], "plane": COLOR["plane"], "关节角配对正确": COLOR["plane"], "关节角配对没改": "#8E44AD",
                "噪声 0.3 像素": COLOR["plane"], "噪声 0.5 像素": "#1B4F8A"}

if __name__ == "__main__":
    say(f"结果目录：{OUT}")
    head = load_file("main") or next((load_file(p.stem) for p in sorted(OUT.glob("*.json"))), None)
    if head:
        say(f"算法提交 {head.get('algorithm', '?')}；判据第 2 版：{head['success_criteria']}")
    lag_table()
    main = main_tables("main", "正式试验：20 种随机架子偏差 × 3 种做法（新种子 20270102）")
    main_tables("main_oldseed", "旧正式种子 20270101 的平面解 20 次（旧办法配对，和改之前逐次对比用，不是独立证据）")
    main_tables("wrong_hole", "核对判据：不用视觉、架子正好挪一个孔距（试管会插进隔壁孔，必须判成不合格）")
    main_tables("review_block", "照搬独立审查的反证：给控制器的孔位写错 0 / 2 / 5 / 10 毫米，给力信号 / 不给力信号")
    jam_real_table("jam_real"); jam_real_table("jam_real_diag")
    sweeps = {}
    for key, names, title, _, split in SWEEPS:
        sweeps[key] = sweep_table(names, title, split=split)
        if args.dir and not sweeps[key]:            # 诊断目录里批次名带 _diag
            names_d = [n + "_diag" for n in ([names] if isinstance(names, str) else names)]
            sweeps[key] = sweep_table(names_d, title + "【诊断】", split=split)

    trials = all_trials()
    if trials:
        focus(trials)

    if OLD.exists():
        say(f"\n\n##### 和改之前（{OLD_NAME}）逐次配对比较：同样的种子和设定，配对方式也和改之前一样（不等待、按 1.5 帧），只差算法 #####")
        say("这些批次用的是改之前看过结果的旧种子，不是独立证据，只用来看同一批设定下算法改动带来了什么变化。")
        allp = pairwise("main_oldseed", "main", "正式种子 20270101 的平面解 20 次", old_filter=lambda r: r["mode"] == "plane")
        for b in ("handeye_rot", "handeye_rot_fine", "handeye_rot_direct", "handeye_trans", "handeye_trans_fine", "handeye_trans_direct", "rack_tilt", "rack_tilt_more", "delay"):
            allp += pairwise(b + "_old4243", b, f"专项 {b}（旧种子 4243，平面解）", old_filter=lambda r: r["mode"] == "plane")
        if allp:
            say(f"\n合计配对 {len(allp)} 次：改之前成功 {sum(ok(a) for a, _ in allp)}，改之后成功 {sum(ok(b) for _, b in allp)}；"
                f"以前成功现在不成功 {sum(ok(a) and not ok(b) for a, b in allp)} 次，以前不成功现在成功 {sum(not ok(a) and ok(b) for a, b in allp)} 次；"
                f"报 done 但不合格 {sum(a['category'] == 'done_but_bad' for a, _ in allp)} -> {sum(b['category'] == 'done_but_bad' for _, b in allp)} 次；"
                f"报 jammed {sum(a['reason'] == 'jammed' for a, _ in allp)} -> {sum(b['reason'] == 'jammed' for _, b in allp)} 次")
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for font in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "Source Han Sans SC", "SimHei", "AR PL UMing CN"):
        if any(f.name == font for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [font]; break
    plt.rcParams["axes.unicode_minus"] = False

    if main:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        panels = [("lat_truth", 1000, "管尖到孔轴的真实横向距离（毫米）", True), ("depth_truth", 1000, "管尖真实进孔深度（毫米，孔口为 0）", False),
                  ("tilt_truth", 180 / np.pi, "管轴和孔轴的真实夹角（度）", False), ("force", 1, "试管上的接触力（牛）", False)]
        for ax, (key, scale, title, logy) in zip(axes.ravel(), panels):
            for mode in ("none", "free", "plane"):
                first = True
                for t in main:
                    if t["result"]["mode"] != mode:
                        continue
                    ax.plot(t["log"]["t"], np.array(t["log"][key]) * scale, color=COLOR[mode], lw=0.9, alpha=0.55, ls="-" if t["result"]["success"] else ":",
                            label=MODE[mode] if first else None)
                    first = False
            ax.set_title(title, fontsize=11); ax.set_xlabel("时间（秒）"); ax.grid(alpha=0.3)
            if logy:
                ax.set_yscale("log"); ax.axhline(c.HOLE_RADIUS * 1000 - c.TUBE_RADIUS * 1000, color="k", lw=0.8, ls="--")
                ax.text(0.2, 1.08, "单边间隙 1 毫米", fontsize=8)
            if key == "depth_truth":
                ax.axhline(c.INSERT_DEPTH * 1000, color="k", lw=0.8, ls="--"); ax.axhline(0, color="k", lw=0.6, ls=":")
            if key == "force":
                ax.axhline(c.SUCCESS["force_max"], color="k", lw=0.8, ls="--")
                top, top_mode = max((max(t["log"]["force"]), t["result"]["mode"]) for t in main)
                ax.set_ylim(-0.5, 30)
                ax.set_title(f"{title}\n纵轴只画到 30 牛；最大的一帧是 {top:.0f} 牛（出在“{MODE[top_mode]}”那一组）", fontsize=10)
        axes[0, 0].legend(frameon=False, fontsize=9)
        cnt = {m: (sum(t["result"]["success"] for t in main if t["result"]["mode"] == m), sum(1 for t in main if t["result"]["mode"] == m)) for m in MODE}
        hist = [k for _, k in FREE_HISTORY] + [cnt["free"][0]]
        fig.suptitle(f"闭环插试管：同一批 20 种架子偏差（种子 20270102），三种做法（实线 = 成功，点线 = 不成功）\n"
                     f"成功次数：{'，'.join(f'{MODE[m]} {rate(*cnt[m])}' for m in MODE)}\n"
                     f"条件：标定值 = 真值（手眼、管尖、码到孔都没有误差），架子平放，力信号没有噪声。平面解的成绩只在这些条件下成立。\n"
                     f"自由解各批不一样：这一批 {cnt['free'][0]}/20，以前四批 {'、'.join(f'{k}/20' for _, k in FREE_HISTORY)}，范围 {min(hist)}~{max(hist)}/20",
                     fontsize=10.5)
        fig.tight_layout(rect=(0, 0, 1, 0.985)); fig.savefig(OUT / "闭环对比.png", dpi=130); plt.close(fig)

    have = {k: v for k, v in sweeps.items() if v}
    if have:
        titles = {key: short for key, _, _, short, _ in SWEEPS}
        ncol = 3; nrow = int(np.ceil(len(have) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(22, 5.2 * nrow), squeeze=False)
        for ax, (name, (levels, series, table)) in zip(axes.ravel(), have.items()):
            x = np.arange(len(levels))
            used = [s for s in series if any((lv, s) in table for lv in levels)]
            width = 0.8 / max(len(used), 1)
            for j, s in enumerate(used):
                col = SERIES_COLOR.get(s, "#555555")
                for xi, lv in zip(x, levels):
                    if (lv, s) not in table:
                        continue
                    n, k, bad = table[(lv, s)]
                    lo, hi = ci(k, n)
                    xpos = xi + (j - (len(used) - 1) / 2) * width
                    ax.bar(xpos, k / n * 100, width * 0.9, color=col, label=MODE.get(s, s) if xi == x[[(l, s) in table for l in levels].index(True)] else None)
                    if bad:
                        ax.bar(xpos, bad / n * 100, width * 0.9, bottom=k / n * 100, color=col, alpha=0.3, hatch="//")
                    ax.errorbar(xpos, k / n * 100, yerr=[[(k / n - lo) * 100], [(hi - k / n) * 100]], color="k", lw=1.0, capsize=3)
                    ax.text(xpos, 104, f"{k}/{n}", ha="center", fontsize=7.5)
            long_labels = max(len(lv) for lv in levels) > 8 or len(levels) > 8
            ax.set_xticks(x); ax.set_xticklabels(levels, fontsize=7 if long_labels else 9, rotation=25 if long_labels else 0, ha="right" if long_labels else "center")
            ax.set_ylim(0, 114); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("成功率（%）"); ax.set_title(titles[name], fontsize=11, pad=24); ax.grid(alpha=0.3, axis="y")
            ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
        for ax in axes.ravel()[len(have):]:
            ax.axis("off")
        fig.suptitle("故意加毛病：每档的成功率。柱子上的数字 = 成功次数/试验次数；黑色竖线 = 95% 置信区间（Clopper-Pearson）；斜线部分 = 控制器报 done 但按真值不合格。\n"
                     "每档只有 3~8 次，置信区间很宽：相邻两档的差别多数分不出来，图上的台阶不是准确的界限。专项用种子 5150；除标了自由解的以外都是平面解。", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT / "暴露毛病.png", dpi=120); plt.close(fig)
    print(f"\n表：{OUT / 'report.txt'}；图：{OUT / '闭环对比.png'}、{OUT / '暴露毛病.png'}")
