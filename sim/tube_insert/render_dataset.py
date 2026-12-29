"""在 Isaac Sim 里摆出一批姿态，渲染手腕相机的图，存成检测用的数据集。不做检测、不做控制。

运行（在项目根目录，无界面）：
    export OMNI_KIT_ACCEPT_EULA=YES
    /home/wanggp/wanggp/project/g1_isaacsim/.venv-isaacsim6/bin/python sim/tube_insert/render_dataset.py

写到 output/tube_insert/dataset/：
    images/<编号>.png   手腕相机的图（640×480）
    obs.json            每张图对应的“控制器也能拿到的量”：实际关节角、这一组的名字、指令的相机高度
    truth.json          每张图对应的仿真真值：码在相机里的真实位姿、架子被挪了多少、接触力等。只给评分脚本用
检测脚本（run_detection.py）只读 images/ 和 obs.json，不读 truth.json。

各组姿态（架子的偏差固定随机种子 SEED；每组都含不偏、8 个边角（±3 厘米, ±3 厘米, ±10 度）和 40 个随机偏差）
    observe   机械臂停在示教位置（对着示教的孔），相机离架子顶面 0.30 / 0.26 / 0.22 / 0.19 米，架子按偏差挪开
    aligned   机械臂的试管轴线对准挪动后的孔（用真值摆的，相当于伺服已经对准；绕竖直轴不跟着转），
              相机高度 0.19（悬停：管尖在孔口上方 2 厘米）/ 0.17（管尖在孔口）/ 0.15 / 0.13 / 0.11（插入 6 厘米）
    jitter    架子固定在一个偏差上，机械臂对准后相机位置再加 ±0.5 毫米的随机小抖动，悬停高度和插到底各 100 张：看单帧噪声
    still     同上但完全不动，各 20 张：看渲染本身帧与帧之间变不变
    sweep     悬停高度，相机以 0.05 米/秒沿 Y 匀速平移 50 帧、停一下、再反向 50 帧（关节速度驱动，不是瞬移）：
              量渲染画面相对关节角滞后几帧
除 sweep 外，机械臂都是直接把关节角设过去的（瞬移），不是运动过去的。
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from isaac_env import Env, ROOT, start_app  # noqa: E402

app = start_app(headless="--gui" not in sys.argv)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import config as c  # noqa: E402
import kin  # noqa: E402

SEED = 20261228
SWEEP_SPEED = 0.05              # 米/秒
SETTLE = 8                      # 摆好姿态后先走这么多个控制周期再取图（比量出来的画面滞后帧数多）
OUT = ROOT / "output" / "tube_insert" / "dataset"
OBSERVE_HEIGHTS = [0.30, 0.26, 0.22, 0.19]
ALIGNED_HEIGHTS = [0.19, 0.17, 0.15, 0.13, 0.11]
JITTER_HEIGHTS = [c.CAM_ABOVE_TIP + c.HOVER_HEIGHT, c.CAM_ABOVE_TIP - c.INSERT_DEPTH]
JITTER_OFFSET = (0.012, -0.020, np.radians(6.0))
QUICK = "--quick" in sys.argv   # 调试用：每组只取几张

rng = np.random.default_rng(SEED)
offsets = [(0.0, 0.0, 0.0)] + [(sx * c.OFFSET_XY, sy * c.OFFSET_XY, sr * c.OFFSET_YAW)
                               for sx in (-1, 1) for sy in (-1, 1) for sr in (-1, 1)]
offsets += [tuple(v) for v in np.column_stack([rng.uniform(-c.OFFSET_XY, c.OFFSET_XY, 40), rng.uniform(-c.OFFSET_XY, c.OFFSET_XY, 40),
                                               rng.uniform(-c.OFFSET_YAW, c.OFFSET_YAW, 40)])]
if QUICK:
    offsets = offsets[:3]

(OUT / "images").mkdir(parents=True, exist_ok=True)
for old in (OUT / "images").glob("*.png"):
    old.unlink()
env = Env(app, ROOT / "usd" / "tube_insert_scene.usda", overview_res=None)
obs, truth = {}, {}
SAFE_Q = kin.ik(c.end_pose_over(c.HOLE_W_NOMINAL, 0.30), kin.Q_SEED)[0]


def record(group, cam_height, offset):
    name = f"{len(obs):04d}"
    cv2.imwrite(str(OUT / "images" / f"{name}.png"), env.wrist_image())
    obs[name] = {"group": group, "cam_height_cmd": cam_height, "q": env.q().tolist()}
    tr = env.truth()
    truth[name] = {"offset": [float(v) for v in offset], "T_C_T": tr["T_C_T"].tolist(), "T_W_T": tr["T_W_T"].tolist(),
                   "T_W_C": tr["T_W_C"].tolist(), "T_W_P": tr["T_W_P"].tolist(),
                   "contact_force": env.contact_force_world().tolist()}
    return name


def place(offset, cam_height, aligned, jitter=(0.0, 0.0, 0.0)):
    """摆架子和机械臂。返回目标末端位姿和实际到位的误差（米）。"""
    T_W_T = c.rack_pose(*offset)
    hole = (T_W_T @ c.hole_in_tag())[:3, 3] if aligned else c.HOLE_W_NOMINAL
    goal = c.end_pose_over(hole + np.asarray(jitter), cam_height)
    q, ep, er = kin.ik(goal, kin.Q_SEED)
    assert ep < 1e-6 and er < 1e-6, f"逆解失败 {offset} {cam_height}"
    assert np.all(q > c.Q_MIN) and np.all(q < c.Q_MAX), "超出关节限位"
    env.teleport(SAFE_Q); env.step(1, render=False)        # 先抬到高处，再挪架子，免得架子扫到试管
    env.set_rack(T_W_T); env.teleport(q); env.step(SETTLE)
    return float(np.linalg.norm(env.truth()["T_W_E"][:3, 3] - goal[:3, 3]))


t0, worst_place = time.time(), 0.0
for h in OBSERVE_HEIGHTS:
    for off in offsets:
        worst_place = max(worst_place, place(off, h, aligned=False)); record("observe", h, off)
print(f"[dataset] observe 完成，累计 {len(obs)} 张，{time.time() - t0:.0f} 秒", flush=True)
for h in ALIGNED_HEIGHTS:
    for off in offsets:
        worst_place = max(worst_place, place(off, h, aligned=True)); record("aligned", h, off)
print(f"[dataset] aligned 完成，累计 {len(obs)} 张，{time.time() - t0:.0f} 秒", flush=True)
for h in JITTER_HEIGHTS:
    for k in range(5 if QUICK else 100):
        jit = np.append(rng.uniform(-0.0005, 0.0005, 2), 0.0)
        dz = rng.uniform(-0.0005, 0.0005)
        worst_place = max(worst_place, place(JITTER_OFFSET, h + dz, aligned=True, jitter=jit)); record("jitter", h, JITTER_OFFSET)
    place(JITTER_OFFSET, h, aligned=True)
    for k in range(3 if QUICK else 20):
        env.step(1); record("still", h, JITTER_OFFSET)
print(f"[dataset] jitter / still 完成，累计 {len(obs)} 张，{time.time() - t0:.0f} 秒", flush=True)

# sweep：真的用关节速度驱动着走，每个控制周期取一次图、关节角和真值。先沿 +Y 走，停一下，再沿 -Y 走回来
env.teleport(SAFE_Q); env.step(1, render=False); env.set_rack(c.rack_pose())
start = c.end_pose_over(c.HOLE_W_NOMINAL + [0.0, -0.02, 0.0], JITTER_HEIGHTS[0])
env.teleport(kin.ik(start, kin.Q_SEED)[0]); env.step(SETTLE)
frame = 0
for direction in (1.0, -1.0):
    for k in range(10 if QUICK else 50):
        env.command(np.linalg.pinv(kin.jacobian(env.q())) @ np.array([0.0, SWEEP_SPEED * direction, 0.0, 0.0, 0.0, 0.0]))
        env.step(1)
        name = record("sweep", JITTER_HEIGHTS[0], (0.0, 0.0, 0.0))
        truth[name]["frame"], truth[name]["direction"] = frame, direction
        frame += 1
    env.command(np.zeros(c.N_JOINTS)); env.step(15)
    frame += 15

meta = {"seed": SEED, "settle_frames": SETTLE, "count": len(obs), "worst_place_error_m": worst_place,
        "max_contact_force_N": max(float(np.linalg.norm(t["contact_force"])) for t in truth.values()),
        "observe_heights": OBSERVE_HEIGHTS, "aligned_heights": ALIGNED_HEIGHTS, "jitter_heights": JITTER_HEIGHTS,
        "jitter_offset": list(JITTER_OFFSET), "offsets_per_height": len(offsets), "quick": QUICK}
(OUT / "obs.json").write_text(json.dumps(obs))
(OUT / "truth.json").write_text(json.dumps({"meta": meta, "samples": truth}))
print(f"[dataset] 共 {len(obs)} 张，写到 {OUT}，用时 {time.time() - t0:.0f} 秒", flush=True)
print(f"[dataset] 摆姿态的最大到位误差 {worst_place * 1000:.4f} 毫米；取图时试管上的最大接触力 {meta['max_contact_force_N']:.3f} 牛", flush=True)
app.close()
