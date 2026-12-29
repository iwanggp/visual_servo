"""物理小测试：机械臂按关节速度驱动，带着试管沿直线往下插。**不是视觉闭环**：
试管对准哪里是用仿真真值摆的（再人为偏开一点），下降过程只用关节角反馈走直线，不看相机。

用途
1. 证明第二步要用的那条链是通的：关节速度指令 -> 机械臂运动 -> 试管和架子物理接触 -> 读出接触力。
2. 量出几种情况下试管上的接触力，给接触力门槛做依据。
3. 核对接触力换到相机系以后的方向。

每种情况：架子挪到一个固定的偏差上，机械臂瞬移到悬停位置（管尖在孔口上方 2 厘米，试管轴线相对孔心偏开 d），
然后以 10 毫米/秒往下走（竖直方向只给恒定的速度指令；横向和姿态按关节角反馈拉回参考直线，增益 5/秒）。
走到规定深度就发零速度停下；如果被挡住（有接触力，并且 0.5 秒内下降不到 0.5 毫米），再压 0.5 秒后停下。
    aligned_insert   d = 0，走到进孔 60 毫米停（正常插入，不该有接触）
    aligned_bottom   d = 0，不设停止深度，一直走到顶住底板（65 毫米）
    brush_0p9        d = 0.9 毫米（间隙 1 毫米以内），走到 60 毫米停
    rim_1p5 / rim_3p0 / rim_5p0   d = 1.5 / 3 / 5 毫米（间隙以外）：圆底先碰到孔沿
    flat_10p0        d = 10 毫米：正好在两个孔中间，落在板面上
关节是速度驱动、没有位置刚度，所以横向受力时机械臂会让开一点：间隙以外的小偏差能不能被圆底“导”进孔里，看结果。

运行（在项目根目录，无界面）：
    export OMNI_KIT_ACCEPT_EULA=YES
    /home/wanggp/wanggp/project/g1_isaacsim/.venv-isaacsim6/bin/python sim/tube_insert/arm_descent_test.py
输出：output/tube_insert/arm_test/（result.json、机械臂下插测试.png、各情况结束时的整体、近景、手腕相机画面）
      usd/tube_insert_descent_aligned.usda、usd/tube_insert_descent_blocked.usda（把记录下来的关节角做成动画，可以在 Isaac Sim 里播放）
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from isaac_env import Env, ROOT, start_app  # noqa: E402

app = start_app(headless="--gui" not in sys.argv)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config as c  # noqa: E402
import kin  # noqa: E402
import scene  # noqa: E402

OUT = ROOT / "output" / "tube_insert" / "arm_test"
SPEED = 0.010                   # 下降速度，米/秒（robot/tube_insert.py 的 insert_speed 默认值）
RACK_OFFSET = (0.012, -0.020, np.radians(6.0))
TOUCH_N, HOLD_FRAMES = 0.2, 25
CASES = [("aligned_insert", 0.0, c.INSERT_DEPTH), ("aligned_bottom", 0.0, None), ("brush_0p9", 0.0009, c.INSERT_DEPTH),
         ("rim_1p5", 0.0015, c.INSERT_DEPTH), ("rim_3p0", 0.0030, c.INSERT_DEPTH), ("rim_5p0", 0.0050, c.INSERT_DEPTH),
         ("flat_10p0", 0.0100, c.INSERT_DEPTH)]
BAKE = {"aligned_insert": "tube_insert_descent_aligned.usda", "flat_10p0": "tube_insert_descent_blocked.usda"}

OUT.mkdir(parents=True, exist_ok=True)
env = Env(app, ROOT / "usd" / "tube_insert_scene.usda")
T_W_T = c.rack_pose(*RACK_OFFSET)
T_W_H = T_W_T @ c.hole_in_tag()
hole = T_W_H[:3, 3]
safe_q = kin.ik(c.end_pose_over(c.HOLE_W_NOMINAL, 0.30), kin.Q_SEED)[0]
results = {}


def tip_state():
    """真值：管尖进孔深度（米，孔口为 0）和到孔轴的横向距离（米）。只用来记录。"""
    p = np.linalg.inv(T_W_H) @ env.truth()["T_W_P"]
    return float(p[2, 3]), float(np.hypot(p[0, 3], p[1, 3]))


for name, d, stop_depth in CASES:
    env.teleport(safe_q); env.step(1, render=False); env.set_rack(T_W_T)
    start = c.end_pose_over(hole + [0.0, d, 0.0], c.CAM_ABOVE_TIP + c.HOVER_HEIGHT)
    q0, ep, er = kin.ik(start, kin.Q_SEED)
    assert ep < 1e-6 and er < 1e-6
    env.teleport(q0); env.step(10)
    log = {k: [] for k in ("t", "q", "depth", "lateral", "f_world", "f_cam", "qd_cmd", "qd")}
    touched_at, blocked_at, phase, k = None, None, "down", 0
    while True:
        q = env.q()
        if phase == "down":
            ref = start.copy(); ref[2, 3] = kin.fk(q)[2, 3]                             # 参考直线：只管横向和姿态，竖直方向不拉
            v = np.concatenate([[0.0, 0.0, -SPEED], np.zeros(3)]) + 5.0 * kin.pose_error(kin.fk(q), ref)
            qd = np.linalg.pinv(kin.jacobian(q)) @ v
        else:
            qd = np.zeros(c.N_JOINTS)
        env.command(qd); env.step(1)
        depth, lateral = tip_state()
        f_w = env.contact_force_world()
        for key, val in zip(log, (k * c.CONTROL_DT, env.q(), depth, lateral, f_w, env.contact_force_cam(), qd, env.qd())):
            log[key].append(np.asarray(val, float).tolist())
        if touched_at is None and np.linalg.norm(f_w) > TOUCH_N:
            touched_at = k
        if phase == "down":
            if blocked_at is None and np.linalg.norm(f_w) > TOUCH_N and k >= HOLD_FRAMES and depth - log["depth"][k - HOLD_FRAMES] < 0.0005:
                blocked_at = k
            if (stop_depth is not None and depth >= stop_depth) or (blocked_at is not None and k - blocked_at >= HOLD_FRAMES) or k * c.CONTROL_DT > 15.0:
                phase, stop_at = "stop", k
        elif k - stop_at >= HOLD_FRAMES:
            break
        k += 1
    f = np.linalg.norm(np.array(log["f_world"]), axis=1)
    fc = np.array(log["f_cam"])
    lat = np.array(log["lateral"])
    res = {"offset_mm": d * 1000, "stop_depth_mm": None if stop_depth is None else stop_depth * 1000, "frames": len(f),
           "touched_frame": touched_at, "blocked_frame": blocked_at, "stop_frame": stop_at, "max_force_N": float(f.max()),
           "final_depth_mm": log["depth"][-1] * 1000, "final_lateral_mm": log["lateral"][-1] * 1000,
           "pushed_aside_mm": float(np.max(np.abs(lat - d)) * 1000),
           "outcome": "被挡住" if blocked_at is not None else "到达停止深度"}
    if touched_at is not None:
        res.update({"force_first_frames_N": f[touched_at:touched_at + 5].round(3).tolist(), "depth_at_touch_mm": log["depth"][touched_at] * 1000,
                    "force_before_stop_mean_N": float(f[max(stop_at - 15, touched_at):stop_at].mean()),
                    "f_cam_before_stop_mean_N": fc[max(stop_at - 15, touched_at):stop_at].mean(axis=0).tolist(),
                    "force_after_stop_N": float(f[-10:].mean())})
    results[name] = {**res, "log": log}
    for tag, image in (("整体", env.overview_image()), ("近景", env.closeup_image()), ("手腕相机", env.wrist_image())):
        cv2.imwrite(str(OUT / f"{name}_{tag}.png"), image)
    print(f"[arm] {name}: 偏开 {d * 1000:.1f} 毫米 -> {res['outcome']}，最终进孔 {res['final_depth_mm']:.2f} 毫米，最大接触力 {res['max_force_N']:.2f} 牛，"
          f"横向被推开最多 {res['pushed_aside_mm']:.3f} 毫米，共 {len(f)} 帧", flush=True)
    if touched_at is not None:
        print(f"[arm]    第 {touched_at} 帧碰到（进孔 {res['depth_at_touch_mm']:.2f} 毫米），之后 5 帧的力 {res['force_first_frames_N']} 牛；停下前 0.3 秒平均 {res['force_before_stop_mean_N']:.2f} 牛，"
              f"相机系里 {np.round(res['f_cam_before_stop_mean_N'], 2).tolist()} 牛；停下后 {res['force_after_stop_N']:.2f} 牛", flush=True)
    if name in BAKE:
        path = ROOT / "usd" / BAKE[name]
        scene.bake_playback(path, T_W_T, [np.array(q0)] * 25 + [np.array(v) for v in log["q"]] + [np.array(log["q"][-1])] * 50, "./textures/tag36h11_0.png")
        print(f"[arm]    动画写到 {path}（{len(log['q']) + 75} 帧，50 帧/秒）", flush=True)

(OUT / "result.json").write_text(json.dumps({"speed": SPEED, "rack_offset": list(RACK_OFFSET), "joint_damping": c.JOINT_DAMPING,
                                             "joint_max_torque": c.JOINT_MAX_TORQUE, "cases": results}, ensure_ascii=False))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
for font in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "Source Han Sans SC", "SimHei", "AR PL UMing CN"):
    if any(f.name == font for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [font]; break
plt.rcParams["axes.unicode_minus"] = False
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
colors = ["#2A7DE1", "#1B9E77", "#66A61E", "#E6AB02", "#D9622B", "#B2182B", "#7B3294"]
labels = {"aligned_insert": "对准，插到 60 毫米停", "aligned_bottom": "对准，顶到底板", "brush_0p9": "偏 0.9 毫米",
          "rim_1p5": "偏 1.5 毫米", "rim_3p0": "偏 3 毫米", "rim_5p0": "偏 5 毫米", "flat_10p0": "偏 10 毫米（两孔中间）"}
for (name, r), col in zip(results.items(), colors):
    t = np.array(r["log"]["t"])
    axes[0].plot(t, np.array(r["log"]["depth"]) * 1000, color=col, label=labels[name])
    axes[1].plot(t, np.linalg.norm(np.array(r["log"]["f_world"]), axis=1), color=col)
    axes[2].plot(t, np.array(r["log"]["lateral"]) * 1000, color=col)
axes[0].axhline(0, color="gray", ls=":", lw=0.8); axes[0].axhline(c.SEAT_DEPTH * 1000, color="gray", ls="--", lw=0.8)
axes[0].set_ylabel("管尖进孔深度（毫米）"); axes[0].set_title("下降 10 毫米/秒（关节速度驱动）"); axes[0].legend(fontsize=8, frameon=False)
axes[1].set_ylabel("试管受到的接触力（牛）"); axes[1].set_title("接触力"); axes[1].set_yscale("symlog", linthresh=1.0)
axes[2].set_ylabel("管尖到孔轴的横向距离（毫米，真值）"); axes[2].set_title("横向位置")
for ax in axes:
    ax.set_xlabel("时间（秒）"); ax.grid(alpha=0.3)
fig.suptitle("机械臂下插测试（物理仿真；对准用的是真值，不是视觉闭环）", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "机械臂下插测试.png", dpi=130)
print(f"[arm] 输出：{OUT}", flush=True)
app.close()
