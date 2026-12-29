"""单独复测“渲染画面比同一时刻读到的关节角晚几帧”，不经过闭环控制器。

做法：架子放在示教位置不动，机械臂用关节速度驱动着匀速平移（和闭环一样是速度指令，不是瞬移）。
每帧的顺序和 closed_loop.py 完全一样：读图 → 读关节角 → 发速度指令 → env.step(1)（4 个物理步 + 渲染一次）。
渲染设置也一样（Env(..., overview_res=None)，只有手腕相机一个渲染输出）。检测用平面解，和闭环主方案一样。

每一组：沿一个方向匀速走一段（正向），停 15 帧，再原路走回来（反向）。方向分横向（世界 X、Y）和深度方向（世界 Z，
相机朝下，所以就是相机的光轴方向）；速度覆盖 1 毫米每帧（靠近时最快）到 0.2 毫米每帧（下插）。
画面如果晚 L 帧，检测到的码位置就是 L 帧之前的，沿运动方向落后 L × 每帧位移；正向反向落后的方向相反，
而检测本身的偏差（静止时也有、随位置变的那部分）正反向走过同一段路时是一样的，所以两者之差能把它消掉。

两种算法都给出来：
    A（第一步 score_detection.py 的算法）：每帧算 落后量 ÷ 每帧位移，正向、反向各自平均，再取两者平均。
    B：把“随位置线性变化的检测偏差”和滞后一起做最小二乘：落后量 = L × 每帧位移 × 方向 + b0 + b1 × 位置。
真值两种都用：物理引擎里的相机位姿（truth），和“这一帧读到的关节角 + 正运动学”（闭环里配对用的就是这个）。

运行（无界面）：
    export OMNI_KIT_ACCEPT_EULA=YES
    PY=/home/wanggp/wanggp/project/g1_isaacsim/.venv-isaacsim6/bin/python
    $PY sim/tube_insert/measure_lag.py
    $PY sim/tube_insert/measure_lag.py --sleep-ms 30 --tag sleep30    # 每帧多等 30 毫秒（只跑横向两组）：看滞后帧数随每帧耗时变不变
    $PY sim/tube_insert/measure_lag.py --gap-ms 20 --tag _gap20      # 闭环现在的做法：两次 step 之间至少隔 20 毫秒（全部组都跑）
    $PY sim/tube_insert/measure_lag.py --png --tag png                # 每帧像第一步那样把图存成 PNG（只跑横向两组）
结果：output/tube_insert/lag/measure_lag.json 和屏幕上的表（同时存成 measure_lag.txt）。
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from isaac_env import Env, ROOT, start_app  # noqa: E402

app = start_app(headless="--gui" not in sys.argv)

import numpy as np  # noqa: E402

import config as c  # noqa: E402
import detect  # noqa: E402
import kin  # noqa: E402

OUT = ROOT / "output" / "tube_insert" / "lag"
OUT.mkdir(parents=True, exist_ok=True)
SLEEP_MS = float(sys.argv[sys.argv.index("--sleep-ms") + 1]) if "--sleep-ms" in sys.argv else 0.0
SAVE_PNG = "--png" in sys.argv
GAP_MS = float(sys.argv[sys.argv.index("--gap-ms") + 1]) if "--gap-ms" in sys.argv else 0.0     # Env.min_gap：两次 step 之间至少隔这么久
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
HOVER = c.CAM_ABOVE_TIP + c.HOVER_HEIGHT        # 相机离架子顶面 0.19 米：管尖在孔口上方 2 厘米
# (名字, 方向（世界系单位向量）, 起点相对孔口正上方的偏移, 起点相机高度, 速度 米/秒, 单程帧数)
RUNS = [
    ("横向Y 悬停高度", (0, 1, 0), (0.0, -0.025, 0.0), HOVER, 0.05, 50),
    ("横向Y 悬停高度", (0, 1, 0), (0.0, -0.025, 0.0), HOVER, 0.025, 100),
    ("横向Y 悬停高度", (0, 1, 0), (0.0, -0.010, 0.0), HOVER, 0.01, 100),
    ("横向X 悬停高度", (1, 0, 0), (-0.025, 0.0, 0.0), HOVER, 0.05, 50),
    ("横向X 悬停高度", (1, 0, 0), (-0.010, 0.0, 0.0), HOVER, 0.01, 100),
    ("深度 0.26→0.19 米（靠近段）", (0, 0, -1), (0.0, 0.0, 0.0), 0.26, 0.05, 70),
    ("深度 0.26→0.19 米（靠近段）", (0, 0, -1), (0.0, 0.0, 0.0), 0.26, 0.025, 140),
    ("深度 0.26→0.24 米", (0, 0, -1), (0.0, 0.0, 0.0), 0.26, 0.01, 100),
    ("深度 0.17→0.11 米（下插段，管在孔里）", (0, 0, -1), (0.0, 0.0, 0.0), 0.17, 0.05, 60),
    ("深度 0.17→0.15 米（下插段）", (0, 0, -1), (0.0, 0.0, 0.0), 0.17, 0.01, 100),
    ("深度 0.13→0.11 米（下插段末尾）", (0, 0, -1), (0.0, 0.0, 0.0), 0.13, 0.01, 100),
]
if SLEEP_MS or SAVE_PNG or "--set" in sys.argv:
    RUNS = [RUNS[0], RUNS[1]]
SKIP = 8          # 每段开头这么多帧在加速，不用
lines = []


def say(text=""):
    print(text, flush=True); lines.append(text)


if "--set" in sys.argv:            # 试渲染器的同步设置：--set /app/asyncRendering=false,/app/hydraEngine/waitIdle=true
    import carb
    for item in sys.argv[sys.argv.index("--set") + 1].split(","):
        key, val = item.split("=")
        carb.settings.get_settings().set(key, {"true": True, "false": False}.get(val, val))
        say(f"[lag] 设置 {key} = {carb.settings.get_settings().get(key)}")
env = Env(app, ROOT / "usd" / "tube_insert_scene.usda", overview_res=None)
env.min_gap = GAP_MS / 1000
T_W_T = c.rack_pose()
safe_q = kin.ik(c.end_pose_over(c.HOLE_W_NOMINAL, 0.30), kin.Q_SEED)[0]
records = []
for name, axis, start, height, speed, n in RUNS:
    axis = np.array(axis, float)
    env.teleport(safe_q); env.step(1, render=False); env.set_rack(T_W_T)
    env.teleport(kin.ik(c.end_pose_over(c.HOLE_W_NOMINAL + np.array(start), height), kin.Q_SEED)[0]); env.step(15)
    frames, max_force, t_wall = [], 0.0, time.time()
    for direction in (1.0, -1.0):
        for k in range(n + 15):
            # ---- 和 closed_loop.py 一样的顺序：读图 → 读关节角 → 发指令 → 走一个控制周期 ----
            image = env.wrist_image()
            if SAVE_PNG:
                import cv2
                cv2.imwrite(str(OUT / "tmp.png"), image)
            if SLEEP_MS:
                time.sleep(SLEEP_MS / 1000)
            q_now = env.q()
            max_force = max(max_force, float(np.linalg.norm(env.contact_force_cam(q_now))))
            tr = env.truth()
            T_W_C_q = kin.fk(q_now) @ c.T_E_C
            det = detect.detect_tag(image, tag_normal_in_cam=T_W_C_q[:3, :3].T @ [0.0, 0.0, 1.0])
            moving = k < n
            frames.append({"dir": direction, "moving": moving, "k": k,
                           "det": None if not det.found else np.asarray(det.t).tolist(),
                           "truth": tr["T_C_T"][:3, 3].tolist(),                               # 物理引擎里的相机位姿算的
                           "truth_q": (np.linalg.inv(T_W_C_q) @ T_W_T)[:3, 3].tolist(),        # 这一帧读到的关节角算的
                           "cam_w": tr["T_W_C"][:3, 3].tolist()})
            twist = np.r_[axis * speed * direction, 0.0, 0.0, 0.0] if moving else np.zeros(6)
            env.command(np.linalg.pinv(kin.jacobian(q_now)) @ twist)
            env.step(1)
    ms = (time.time() - t_wall) / len(frames) * 1000
    records.append({"name": name, "axis": axis.tolist(), "speed": speed, "n": n, "max_force_N": max_force, "frames": frames, "ms_per_frame": ms})
    say(f"[lag] 跑完：{name} {speed * c.CONTROL_DT * 1000:.1f} 毫米/帧，{len(frames)} 帧，试管上最大接触力 {max_force:.3f} 牛，每帧实际耗时 {ms:.1f} 毫秒")
(OUT / f"measure_lag{TAG}.json").write_text(json.dumps({"image_lag_frames_in_config": c.IMAGE_LAG_FRAMES, "runs": records}))


def estimate(rec, key):
    """返回 A 法的（正向平均, 正向标准差, 反向平均, 反向标准差, 帧数）和 B 法的（滞后, 标准误差, b1）。"""
    fr = rec["frames"]
    per = {1.0: [], -1.0: []}
    rows, ys = [], []
    for a, b in zip(fr[:-1], fr[1:]):
        if not (b["moving"] and a["moving"] and b["k"] >= SKIP and a["dir"] == b["dir"]) or b["det"] is None:
            continue
        step = np.array(b[key]) - np.array(a[key])              # 码在相机里这一帧移动了多少（真值）
        if np.linalg.norm(step) < 1e-5:
            continue
        behind = np.array(b[key]) - np.array(b["det"])          # 真值比检测值“超前”多少
        u = step / np.linalg.norm(step) * b["dir"]              # 正向时的运动方向（两个方向统一成同一根轴）
        per[b["dir"]].append(float(behind @ step) / float(step @ step))
        pos = float(np.array(b[key]) @ u)
        rows.append([np.linalg.norm(step) * b["dir"], 1.0, pos]); ys.append(float(behind @ u))
    A, y = np.array(rows), np.array(ys)
    A[:, 2] -= A[:, 2].mean()
    co, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    sigma2 = float(((y - A @ co) ** 2).sum()) / max(len(y) - 3, 1)
    se = float(np.sqrt(sigma2 * np.linalg.inv(A.T @ A)[0, 0]))
    f, b_ = per[1.0], per[-1.0]
    hist = np.bincount(np.clip(np.round(f + b_).astype(int), 0, 5), minlength=6).tolist()
    return (np.mean(f), np.std(f), np.mean(b_), np.std(b_), len(f) + len(b_), hist), (float(co[0]), se, float(co[2]), float(co[1]) * 1000,
                                                                               float(np.sqrt(sigma2)) * 1000)


def lag1_resid(rec):
    """假设画面正好晚 1 帧：检测值 - 上一帧的真值，去掉随位置线性变化的检测偏差之后还剩多少（毫米）。有哪一帧不是晚 1 帧，这里会变大。"""
    fr = rec["frames"]
    d = np.array([np.array(b["det"]) - np.array(a["truth"]) for a, b in zip(fr[:-1], fr[1:]) if b["det"] is not None])
    pos = np.array([a["truth"] for a, b in zip(fr[:-1], fr[1:]) if b["det"] is not None])
    A = np.c_[pos, np.ones(len(pos))]
    return float(np.sqrt(((d - A @ np.linalg.lstsq(A, d, rcond=None)[0]) ** 2).sum(1).mean())) * 1000


say("\n===== 画面比关节角晚几帧（单独复测；每帧顺序、渲染设置和闭环一样）=====")
say("每帧位移(毫米) | 方向和位置 | A 法：正向 / 反向 / 两者平均（帧） | B 法：滞后 ± 标准误差（帧），检测偏差随位置的斜率，拟合残差(毫米) | 真值用关节角算时的 A 平均 / B")
summary = []
for rec in records:
    (fm, fs, bm, bs, cnt, hist), (lag_b, se, slope, b0, resid) = estimate(rec, "truth")
    (fm2, _, bm2, _, _, _), (lag_b2, se2, _, _, _) = estimate(rec, "truth_q")
    mm = rec["speed"] * c.CONTROL_DT * 1000
    say(f"{mm:4.1f} | {rec['name']:24s} | {fm:5.2f}±{fs:.2f} / {bm:5.2f}±{bs:.2f} / {(fm + bm) / 2:5.2f}（{cnt} 帧） | "
        f"{lag_b:5.2f} ± {se:.2f}，斜率 {slope * 100:+.2f}%，常数 {b0:+.2f} 毫米，残差 {resid:.3f} | {(fm2 + bm2) / 2:5.2f} / {lag_b2:5.2f} ± {se2:.2f}"
        + (f" | 逐帧取整后落在 0~5 帧的帧数 {hist}" if "横向" in rec["name"] else "")
        + f" | 按固定晚 1 帧扣掉之后的残差 RMS {lag1_resid(rec):.3f} 毫米" + f" | 每帧耗时 {rec['ms_per_frame']:.1f} 毫秒")
    summary.append({"name": rec["name"], "mm_per_frame": mm, "A_forward": fm, "A_backward": bm, "A_mean": (fm + bm) / 2,
                    "B_lag": lag_b, "B_se": se, "B_slope": slope, "A_mean_q": (fm2 + bm2) / 2, "B_lag_q": lag_b2, "max_force_N": rec["max_force_N"]})
(OUT / f"measure_lag_summary{TAG}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
(OUT / f"measure_lag{TAG}.txt").write_text("\n".join(lines) + "\n")
app.close()
