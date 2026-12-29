"""核对闭环里“图像和关节角的配对”：传给控制器的 q 是不是拍图那一刻的关节角，q_now 是不是这一刻的。

只读 closed_loop.py 存下来的记录（默认 --batch pairing），不启动 Isaac。

办法：比“相邻两帧之间码在相机里移动了多少”。
    一边是图像里检测到的：这一帧的码位置 - 上一帧的码位置；
    另一边是由关节角算的：拿传给 step 的 q（记录里的 q_img）加上架子的真实位姿，算出码应该在相机里的位置，同样取相邻两帧之差。
    q 如果确实是拍图那一刻的，两边逐帧对得上；把 q 的序列故意错开几帧再比，机械臂加速、减速、换阶段的那些帧就对不上，差值变大。
为什么比“移动量”而不直接比位置：检测到的位置本身有偏差（深度方向约 1%，静止时也有，随距离变）。直接比位置的话，
匀速运动时“晚几帧”造成的落后和这个偏差分不开，会把滞后估错（第一次核对就是这样估成了 2 帧多）。相邻两帧相减，偏差基本抵消。
画面到底晚几帧，由 measure_lag.py 单独量（正向反向各走一趟相减），这里只核对闭环里的接法。

另外两项：
    记录里传给 step 的 q 是不是等于“认为的滞后帧数之前（前后两帧线性插值）”的关节角；
    用 q_now 算出的末端位置和物理引擎里末端真实位置差多少（差得小说明 q_now 是这一刻的）。

运行：
    PY=/home/wanggp/wanggp/project/g1_isaacsim/.venv-isaacsim6/bin/python
    $PY sim/tube_insert/check_pairing.py [--batch pairing] [--dir 子目录]
结果打印出来，并写到 output/tube_insert/closed_loop/[子目录/]配对核对_<批次>.md。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as c  # noqa: E402
import kin  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--dir", default="")
parser.add_argument("--batch", default="pairing")
args = parser.parse_args()
BASE = Path(__file__).resolve().parents[2] / "output/tube_insert/closed_loop" / args.dir
SHIFTS = (-10, -5, -3, -2, -1, -0.5, 0, 0.5, 1, 2, 3, 5, 10)       # 把 q 的序列错开这么多帧（正数 = 用更早的关节角）


def q_at(qs, x):
    """关节角序列在（可以不是整数的）帧号 x 处的值，前后两帧线性插值。"""
    x = float(np.clip(x, 0, len(qs) - 1))
    lo = int(np.floor(x)); hi = min(lo + 1, len(qs) - 1)
    return qs[lo] + (qs[hi] - qs[lo]) * (x - lo)


def analyse(tr, lag_cfg):
    res, log = tr["result"], tr["log"]
    qs, q_img = np.array(log["q"]), np.array(log["q_img"])
    T_W_T = np.array(res["T_W_T_truth"])
    extra, pair_ok = res["extra_delay"], res["pair_correct"]
    lag_used = lag_cfg + (extra if pair_ok else 0)
    det = np.array([[np.nan] * 3 if v is None else v for v in log["tag_t"]], float)

    def pred(seq):
        return np.array([(np.linalg.inv(kin.fk(q) @ c.T_E_C) @ T_W_T)[:3, 3] for q in seq])
    start = int(extra + 8)
    use = [i for i in range(start + 1, len(qs)) if not np.isnan(det[i, 0]) and not np.isnan(det[i - 1, 0])
           and log["phase"][i] in ("approach", "align", "insert")]
    d_det = det[use] - det[[i - 1 for i in use]]
    rows = {}
    for s in SHIFTS:
        # 传给 step 的 q 再往前（s > 0）或往后（s < 0）错开 s 帧：等于用 lag_used + s 帧之前的关节角
        p = pred([q_at(qs, i - lag_used - s) for i in range(len(qs))])
        diff = (p[use] - p[[i - 1 for i in use]]) - d_det
        rows[s] = (float(np.sqrt((diff ** 2).sum(1).mean())) * 1000, float(np.abs(diff).max()) * 1000)
    p0 = pred(q_img)
    diff0 = (p0[use] - p0[[i - 1 for i in use]]) - d_det
    as_logged = (float(np.sqrt((diff0 ** 2).sum(1).mean())) * 1000, float(np.abs(diff0).max()) * 1000)
    # 位置本身的差（含检测偏差），只作参考
    pos = np.linalg.norm(p0[use] - det[use], axis=1)
    d_qimg = max(float(np.max(np.abs(q_img[i] - q_at(qs, i - lag_used)))) for i in range(int(np.ceil(lag_used)) + 1, len(qs)))
    move = np.linalg.norm(d_det, axis=1)
    return dict(label=res["label"], extra=extra, pair_ok=pair_ok, n=len(use), lag_used=lag_used, rows=rows, as_logged=as_logged,
                best=min(rows, key=lambda s: rows[s][0]), pos_mean=float(pos.mean()) * 1000, pos_max=float(pos.max()) * 1000,
                move_mean=float(move.mean()) * 1000, move_max=float(move.max()) * 1000,
                d_qimg=d_qimg, fk_err=float(np.max(log["fk_err"])) * 1000, status=res["status"], reason=res["reason"] or "")


def main():
    data = json.loads((BASE / f"{args.batch}.json").read_text())
    lag_cfg = data["image_lag_frames"]
    out = [f"# 图像和关节角的配对核对（{args.batch}.json）", "",
           f"这一批认为画面比关节角晚 {lag_cfg:g} 帧；两次 step 之间至少等 {data.get('render_min_gap_s', 0) * 1000:g} 毫秒。",
           "比的是相邻两帧之间码在相机里的移动量：检测到的 对 由关节角算的。只统计靠近、对准、下插阶段里码检测到的帧。", ""]
    for k, tr in enumerate(data["trials"]):
        a = analyse(tr, lag_cfg)
        out += [f"## 试验 {k}：{a['label']}（额外延迟 {a['extra']} 帧，配对{'正确' if a['pair_ok'] else '没改'}；结果 {a['status']} {a['reason']}）", "",
                f"统计 {a['n']} 帧；每帧移动量平均 {a['move_mean']:.3f}、最大 {a['move_max']:.3f} 毫米。",
                f"用记录里传给 step 的 q 算：移动量之差 RMS {a['as_logged'][0]:.4f}、最大 {a['as_logged'][1]:.3f} 毫米；"
                f"位置之差（含检测本身的偏差）平均 {a['pos_mean']:.2f}、最大 {a['pos_max']:.2f} 毫米。", "",
                "| 把 q 错开的帧数（0 = 闭环里用的） | 相当于用几帧之前的关节角 | 移动量之差 RMS（毫米） | 最大（毫米） | |", "|---|---|---|---|---|"]
        for s in SHIFTS:
            m, mx = a["rows"][s]
            out.append(f"| {s:+g} | {a['lag_used'] + s:g} | {m:.4f} | {mx:.3f} | {'最小' if s == a['best'] else ''} |")
        out += ["", f"- 记录里传给 step 的 q 和“{a['lag_used']:g} 帧之前插值出的关节角”最大相差 {a['d_qimg']:.2e} 弧度。",
                f"- 用 q_now 算的末端位置和物理引擎里末端真实位置最大相差 {a['fk_err']:.4f} 毫米（q_now 是这一刻的）。", ""]
    text = "\n".join(out)
    (BASE / f"配对核对_{args.batch}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
