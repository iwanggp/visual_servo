"""把检测输出（detections.json）和仿真真值（truth.json）放在一起评分、画图。不需要 Isaac Sim。

运行（在项目根目录）：
    /home/wanggp/wanggp/project/g1_isaacsim/.venv-isaacsim6/bin/python sim/tube_insert/score_detection.py

真值只在这个脚本里用。输出：屏幕上的表、output/tube_insert/detection_scores.json、output/tube_insert/检测误差.png

每张图算这些误差（检测值对真值）
    平移    码中心位置差的长度（毫米）
    转角    两个姿态之间的夹角（度）
    倾角    码面法线方向的夹角（度）——也就是估出来的孔轴歪了多少
    竖直轴转角  绕码面法线的转角差（度）
    孔口横向  由检测推算的孔口中心，相对真实孔口中心，在垂直于试管轴线方向上差多少（毫米）
    控制量横向  控制器会算的“管尖到孔轴的距离”这个二维量，检测值和真值之差的长度（毫米）。它还包含“孔轴估歪了 × 管尖离孔口的高度”
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as c  # noqa: E402
import detect  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "output" / "tube_insert" / "dataset"
OUT = ROOT / "output" / "tube_insert"


def angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def errors(T_det, T_true):
    R_err = T_det[:3, :3].T @ T_true[:3, :3]             # 在码系里看两个姿态差多少
    tilt = float(np.degrees(np.arccos(np.clip(T_det[:3, 2] @ T_true[:3, 2], -1, 1))))
    yaw = float(np.degrees(np.arctan2(R_err[1, 0] - R_err[0, 1], R_err[0, 0] + R_err[1, 1])))
    H_det, H_true = T_det @ c.hole_in_tag(), T_true @ c.hole_in_tag()
    d = H_det[:3, 3] - H_true[:3, 3]
    lat_det, lat_true = detect.tip_error(H_det), detect.tip_error(H_true)
    # 两个“横向”二维量各自写在自己的孔系里；孔系的 X、Y 随码转，先都换到相机系再相减
    v_det = H_det[:3, :2] @ lat_det[3]
    v_true = H_true[:3, :2] @ lat_true[3]
    return {"trans_mm": float(np.linalg.norm(T_det[:3, 3] - T_true[:3, 3]) * 1000), "rot_deg": angle_deg(R_err),
            "tilt_deg": tilt, "yaw_deg": abs(yaw), "depth_mm": float(abs(T_det[2, 3] - T_true[2, 3]) * 1000),
            "hole_lat_mm": float(np.hypot(d[0], d[1]) * 1000),          # 试管轴线平行于相机 Z，所以垂直于管轴 = 相机的 XY
            "ctrl_lat_mm": float(np.linalg.norm(v_det - v_true) * 1000),
            "ctrl_tilt_deg": float(abs(np.degrees(lat_det[2] - lat_true[2]))),
            # 带方向的倾角误差：检测到的码面法线减去真的法线，在相机系 X（画面向右）、Y（画面向下）两个方向上的分量，换成度
            "tilt_x_deg": float(np.degrees(T_det[0, 2] - T_true[0, 2])), "tilt_y_deg": float(np.degrees(T_det[1, 2] - T_true[1, 2]))}


def corners_in_view(T_true):
    """真实的码（含白边）四个角是不是都在画面里。只用真值算，说明“没看到”是不是因为出了视野。"""
    h = c.TAG_PATCH / 2
    p = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]]) @ T_true[:3, :3].T + T_true[:3, 3]
    uv = p[:, :2] / p[:, 2:3] * c.FOCAL_PX + [c.CX, c.CY]
    return bool(np.all((uv[:, 0] >= 0) & (uv[:, 0] <= c.IMG_W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= c.IMG_H - 1)))


def corner_error_px(corners_det, T_true):
    """检测到的四个角点 - 真值位姿投影出来的四个角点（4×2，像素）。真实的码面比架子顶面高 TAG_LIFT。"""
    p = (detect.TAG_CORNERS + [0, 0, c.TAG_LIFT]) @ T_true[:3, :3].T + T_true[:3, 3]
    uv = p[:, :2] / p[:, 2:3] * c.FOCAL_PX + [c.CX, c.CY]
    return np.asarray(corners_det) - uv


def stats(values):
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return None
    return {"n": int(len(v)), "median": float(np.median(v)), "max": float(v.max()), "mean": float(v.mean()), "std": float(v.std())}


KEYS = ["trans_mm", "rot_deg", "tilt_deg", "yaw_deg", "depth_mm", "hole_lat_mm", "ctrl_lat_mm"]
LABELS = {"trans_mm": "平移(毫米)", "rot_deg": "转角(度)", "tilt_deg": "倾角(度)", "yaw_deg": "竖直轴转角(度)", "depth_mm": "深度(毫米)",
          "hole_lat_mm": "孔口横向(毫米)", "ctrl_lat_mm": "控制量横向(毫米)"}

if __name__ == "__main__":
    obs = json.loads((DATA / "obs.json").read_text())
    truth_file = json.loads((DATA / "truth.json").read_text())
    truth, meta = truth_file["samples"], truth_file["meta"]
    dets = json.loads((DATA / "detections.json").read_text())
    rows = []
    for name, o in obs.items():
        T_true = np.array(truth[name]["T_C_T"])
        row = {"name": name, "group": o["group"], "h": o["cam_height_cmd"], "in_view": corners_in_view(T_true),
               "offset": truth[name]["offset"], "frame": truth[name].get("frame")}
        for mode in ("free", "plane", "free_noisy", "plane_noisy"):
            d = dets[name][mode]
            row[mode] = errors(np.array(d["T_C_T"]), T_true) if d["found"] else None
            if d["found"]:
                row[mode]["ambiguity"] = d["ambiguity"]; row[mode]["T"] = d["T_C_T"]
                row[mode]["corner_px"] = corner_error_px(d["corners"], T_true).tolist()
        rows.append(row)

    report = {"meta": meta, "tables": {}}
    print(f"数据集：{meta['count']} 张，架子偏差随机种子 {meta['seed']}，每个高度 {meta['offsets_per_height']} 种偏差")
    for mode, title in [("free", "自由解"), ("plane", "平面解"), ("free_noisy", "自由解 + 图像噪声"), ("plane_noisy", "平面解 + 图像噪声")]:
        print(f"\n===== {title} =====")
        print("组        相机高度  张数 漏检 码出画面 | " + " | ".join(f"{LABELS[k]} 中位/最大" for k in KEYS))
        for group in ("observe", "aligned"):
            sub_all = [r for r in rows if r["group"] == group]
            for h in sorted({r["h"] for r in sub_all}, reverse=True) + [None]:
                sub = [r for r in sub_all if h is None or r["h"] == h]
                ok = [r[mode] for r in sub if r[mode]]
                miss = len(sub) - len(ok)
                out_view = sum(not r["in_view"] for r in sub)
                entry = {"n": len(sub), "missed": miss, "tag_out_of_view": out_view,
                         "missed_while_in_view": sum(r[mode] is None and r["in_view"] for r in sub),
                         **{k: stats([e[k] for e in ok]) for k in KEYS}}
                report["tables"][f"{mode}/{group}/{'all' if h is None else f'{h:.2f}'}"] = entry
                cells = " | ".join(f"{entry[k]['median']:7.3f} /{entry[k]['max']:7.3f}" if entry[k] else "      —        " for k in KEYS)
                print(f"{group:8s} {'全部' if h is None else f'{h:.2f} 米':>7s} {len(sub):5d} {miss:4d} {out_view:6d}   | {cells}")

    # 单帧噪声：jitter 和 still 两组，给均值和标准差
    print("\n===== 单帧误差的均值 ± 标准差（jitter：位置小抖动 100 张；still：完全不动 20 张）=====")
    for mode, title in [("free", "自由解"), ("plane", "平面解"), ("free_noisy", "自由解 + 图像噪声"), ("plane_noisy", "平面解 + 图像噪声")]:
        for group in ("jitter", "still"):
            for h in sorted({r["h"] for r in rows if r["group"] == group}, reverse=True):
                sub = [r for r in rows if r["group"] == group and r["h"] == h]
                ok = [r[mode] for r in sub if r[mode]]
                entry = {"n": len(sub), "missed": len(sub) - len(ok), "tag_out_of_view": sum(not r["in_view"] for r in sub),
                         **{k: stats([e[k] for e in ok]) for k in KEYS}}
                if ok:      # 带符号的横向误差分量，看是固定偏差还是抖动
                    Ts = np.array([e["T"] for e in ok])
                    entry["pos_std_mm"] = (Ts[:, :3, 3].std(axis=0) * 1000).tolist()
                report["tables"][f"{mode}/{group}/{h:.2f}"] = entry
                text = "；".join(f"{LABELS[k]} {entry[k]['mean']:.3f} ± {entry[k]['std']:.3f}" for k in ("tilt_deg", "hole_lat_mm", "ctrl_lat_mm", "yaw_deg", "depth_mm")
                                ) if ok else "全部没看到码"
                print(f"{title:12s} {group:6s} 相机高度 {h:.2f} 米（管尖{'在孔口上方' if h > c.CAM_ABOVE_TIP else '进孔'} {abs(h - c.CAM_ABOVE_TIP) * 1000:.0f} 毫米）"
                      f" {len(sub)} 张，漏检 {len(sub) - len(ok)}：{text}")

    # 自由解的倾角误差带不带固定方向：按相机高度分开，给相机系 X、Y 两个分量的均值 ± 标准差。
    # 均值明显不为零 = 有固定朝一边歪的偏差（滤波去不掉）；均值接近零而标准差大 = 每帧乱抖（滤波能压）。
    # 隔板在孔口下方 37 ~ 40 毫米，所以特别看进孔 20、40 毫米（相机高度 0.15、0.13 米）这两档。
    print("\n===== 自由解倾角误差的方向（检测法线 - 真法线，相机系 X 向右、Y 向下，单位度；均值 ± 标准差）=====")
    report["signed_tilt"] = {}
    for mode, title in [("free", "自由解"), ("free_noisy", "自由解 + 图像噪声")]:
        for group in ("aligned", "jitter", "still"):
            for h in sorted({r["h"] for r in rows if r["group"] == group}, reverse=True):
                ok = [r[mode] for r in rows if r["group"] == group and r["h"] == h and r[mode]]
                if not ok:
                    continue
                tx = np.array([e["tilt_x_deg"] for e in ok]); ty = np.array([e["tilt_y_deg"] for e in ok])
                entry = {"n": len(ok), "x_mean": float(tx.mean()), "x_std": float(tx.std()), "y_mean": float(ty.mean()), "y_std": float(ty.std()),
                         "bias_deg": float(np.hypot(tx.mean(), ty.mean())), "tilt_mean": float(np.mean([e["tilt_deg"] for e in ok]))}
                report["signed_tilt"][f"{mode}/{group}/{h:.2f}"] = entry
                tip = (h - c.CAM_ABOVE_TIP) * 1000
                print(f"{title:12s} {group:7s} 相机高度 {h:.2f} 米（管尖{'在孔口上方' if tip > 0 else '进孔'} {abs(tip):.0f} 毫米）{len(ok):3d} 张："
                      f"X {entry['x_mean']:+.3f} ± {entry['x_std']:.3f}，Y {entry['y_mean']:+.3f} ± {entry['y_std']:.3f}，"
                      f"固定偏差大小 {entry['bias_deg']:.3f}，单帧倾角误差平均 {entry['tilt_mean']:.3f}")

    # 角点像素误差：检测到的角点 - 真值投影的角点。分 u（横）、v（竖）两个方向给均值（系统偏差）和标准差；
    # 再给“沿着从码中心向外的方向”的分量：正数表示检测到的码比真的大一圈，负数表示小一圈。
    print("\n===== 角点像素误差（检测 - 真值投影；每张图 4 个角点）=====")
    report["corner_px"] = {}
    for label, noisy in (("原图", "free"), ("加图像噪声", "free_noisy")):
        for group, h in [("jitter", hh) for hh in sorted({r["h"] for r in rows if r["group"] == "jitter"}, reverse=True)] + [
                ("still", hh) for hh in sorted({r["h"] for r in rows if r["group"] == "still"}, reverse=True)] + [("observe", None), ("aligned", None)]:
            sub = [r for r in rows if r["group"] == group and (h is None or r["h"] == h) and r[noisy]]
            if not sub:
                continue
            e = np.array([r[noisy]["corner_px"] for r in sub])                         # N×4×2
            centers = np.array([np.mean(dets[r["name"]][noisy]["corners"], axis=0) for r in sub])
            out_dir = np.array(dets_corners := [dets[r["name"]][noisy]["corners"] for r in sub]) - centers[:, None, :]
            out_dir /= np.linalg.norm(out_dir, axis=2, keepdims=True)
            radial = np.sum(e * out_dir, axis=2)
            per_image_mean = e.mean(axis=1)                                             # 每张图 4 个角的平均：整体平移
            entry = {"n_images": len(sub), "u_mean": float(e[..., 0].mean()), "u_std": float(e[..., 0].std()),
                     "v_mean": float(e[..., 1].mean()), "v_std": float(e[..., 1].std()),
                     "radial_mean": float(radial.mean()), "radial_std": float(radial.std()),
                     "norm_mean": float(np.linalg.norm(e, axis=2).mean()), "norm_max": float(np.linalg.norm(e, axis=2).max()),
                     "frame_to_frame_std_u": float(per_image_mean[:, 0].std()), "frame_to_frame_std_v": float(per_image_mean[:, 1].std()),
                     "per_corner_std_u": float(e[..., 0].std(axis=0).mean()), "per_corner_std_v": float(e[..., 1].std(axis=0).mean())}
            key = f"{noisy}/{group}/{'all' if h is None else f'{h:.2f}'}"
            report["corner_px"][key] = entry
            where = "全部高度" if h is None else f"相机高度 {h:.2f} 米"
            print(f"{label:6s} {group:7s} {where} {len(sub):3d} 张：u {entry['u_mean']:+.3f} ± {entry['u_std']:.3f}，v {entry['v_mean']:+.3f} ± {entry['v_std']:.3f}，"
                  f"向外 {entry['radial_mean']:+.3f} ± {entry['radial_std']:.3f}，长度平均 {entry['norm_mean']:.3f} 最大 {entry['norm_max']:.3f}；"
                  f"同一个角点在这组图之间的标准差 u {entry['per_corner_std_u']:.3f} v {entry['per_corner_std_v']:.3f}（像素）")

    # 画面滞后：sweep 组里相机匀速平移。画面如果比关节角（和真值）晚 L 帧，检测到的码位置就等于 L 帧之前的真值，
    # 沿运动方向看会落后 L × 每帧位移。来回各走一趟取平均，检测本身的固定偏差正好抵消。
    sweep = sorted([r for r in rows if r["group"] == "sweep"], key=lambda r: r["frame"])
    if len(sweep) > 8:
        lags = {}
        for direction in (1.0, -1.0):
            run = [r for r in sweep if truth[r["name"]]["direction"] == direction][5:]      # 前 5 帧在加速，不用
            vals = []
            for a, b in zip(run[:-1], run[1:]):
                step = np.array(truth[b["name"]]["T_C_T"])[:3, 3] - np.array(truth[a["name"]]["T_C_T"])[:3, 3]
                if b["plane"] is not None and np.linalg.norm(step) > 1e-5:
                    behind = np.array(b["plane"]["T"])[:3, 3] - np.array(truth[b["name"]]["T_C_T"])[:3, 3]
                    vals.append(-(behind @ step) / (step @ step))
            lags[direction] = (float(np.mean(vals)), float(np.std(vals)), len(vals))
        lag = (lags[1.0][0] + lags[-1.0][0]) / 2
        report["lag"] = {"forward_frames": lags[1.0], "backward_frames": lags[-1.0], "lag_frames": lag, "lag_seconds": lag * c.CONTROL_DT}
        print("\n===== 画面滞后（悬停高度，相机 0.05 米/秒匀速平移，每帧走 1 毫米，来回各一趟）=====")
        print(f"正向 {lags[1.0][0]:.2f} ± {lags[1.0][1]:.2f} 帧（{lags[1.0][2]} 帧），反向 {lags[-1.0][0]:.2f} ± {lags[-1.0][1]:.2f} 帧（{lags[-1.0][2]} 帧）")
        print(f"画面比同一时刻读到的关节角晚 {lag:.2f} 帧（{lag * c.CONTROL_DT * 1000:.0f} 毫秒）")

    (OUT / "detection_scores.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))

    # ---------- 图 ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for font in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "Source Han Sans SC", "SimHei", "AR PL UMing CN"):
        if any(f.name == font for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [font]; break
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    colors = {"free": "#D9622B", "plane": "#2A7DE1"}
    names = {"free": "自由解", "plane": "平面解"}
    panels = [("trans_mm", "码中心位置误差（毫米）"), ("tilt_deg", "码面倾角误差（度）"), ("yaw_deg", "绕竖直轴转角误差（度）"),
              ("hole_lat_mm", "孔口横向位置误差（毫米）"), ("ctrl_lat_mm", "“管尖到孔轴”这个控制量的误差（毫米）")]
    main = [r for r in rows if r["group"] in ("observe", "aligned")]
    for ax, (key, title) in zip(axes.ravel(), panels):
        for mode, shift in (("free", -0.003), ("plane", 0.003)):
            for group, marker in (("observe", "o"), ("aligned", "^")):
                pts = [(r["h"] + shift, r[mode][key]) for r in main if r["group"] == group and r[mode]]
                if pts:
                    ax.scatter(*zip(*pts), s=10, alpha=0.45, color=colors[mode], marker=marker, linewidths=0,
                               label=f"{names[mode]}，{'停在示教位置' if group == 'observe' else '已对准孔'}")
        ax.set_title(title); ax.set_xlabel("相机离架子顶面的高度（米）"); ax.grid(alpha=0.3); ax.invert_xaxis()
        ax.axvline(c.CAM_ABOVE_TIP, color="gray", lw=0.8, ls="--")
    axes[0, 0].legend(fontsize=8, frameon=False)
    ax = axes[1, 2]
    hs = sorted({r["h"] for r in main if r["group"] == "aligned"}, reverse=True)
    miss = [sum(r["free"] is None for r in main if r["group"] == "aligned" and r["h"] == h) for h in hs]
    outv = [sum(not r["in_view"] for r in main if r["group"] == "aligned" and r["h"] == h) for h in hs]
    total = [sum(1 for r in main if r["group"] == "aligned" and r["h"] == h) for h in hs]
    x = np.arange(len(hs))
    ax.bar(x - 0.2, miss, 0.4, color="#D9622B", label="没检测到码")
    ax.bar(x + 0.2, outv, 0.4, color="#888888", label="码（含白边）有角出了画面")
    ax.set_xticks(x); ax.set_xticklabels([f"{h:.2f}\n共{n}张" for h, n in zip(hs, total)])
    ax.set_ylim(0, max(5, max(miss + outv) + 1))
    if max(miss + outv) == 0:
        ax.text(0.5, 0.5, "各高度都是 0 张", transform=ax.transAxes, ha="center", va="center", fontsize=12, color="gray")
    ax.set_title("已对准孔时：各高度没看到码的张数"); ax.set_xlabel("相机高度（米）"); ax.legend(fontsize=8, frameon=False); ax.grid(alpha=0.3, axis="y")
    fig.suptitle(f"手腕相机检测码的误差（对仿真真值）；虚线 = 管尖正好在孔口（相机高度 {c.CAM_ABOVE_TIP:.2f} 米），往右是往下插", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "检测误差.png", dpi=130)
    print(f"\n图：{OUT / '检测误差.png'}\n数字：{OUT / 'detection_scores.json'}")
