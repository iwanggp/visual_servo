"""插试管的闭环仿真：渲染手腕相机图像 → 检测码 → robot/tube_insert.py 的控制器 → 关节速度指令 → 物理仿真 → 下一帧。

运行（在项目根目录，无界面）：
    export OMNI_KIT_ACCEPT_EULA=YES
    PY=/home/wanggp/wanggp/project/g1_isaacsim/.venv-isaacsim6/bin/python
    $PY sim/tube_insert/closed_loop.py --batch main            # 正式的 20 次 × 3 种做法
    $PY sim/tube_insert/closed_loop.py --batch tune            # 调参用（另一个随机种子）
    $PY sim/tube_insert/closed_loop.py --batch handeye_rot     # 专项批次（新种子 5150）：handeye_rot[_fine|_direct] handeye_trans[_fine|_direct]
                                                               #   rack_tilt rack_tilt_more combined delay delay_more delay_noise noise occlusion wrong_hole
    $PY sim/tube_insert/closed_loop.py --batch delay_old4243   # 批次名加 _old4243：旧种子、只跑平面解，和改之前逐次对比（不是独立证据）
    $PY sim/tube_insert/closed_loop.py --batch main_oldseed    # 旧正式种子 20270101 的平面解 20 次，和改之前逐对比较
    $PY sim/tube_insert/closed_loop.py --batch jam_real        # 孔位故意写错 2 毫米，看真实接触下的卡住判断；review_block 是照搬独立审查的反证
    $PY sim/tube_insert/closed_loop.py --batch pairing         # 给 check_pairing.py 核对图像和关节角配对用
    $PY sim/tube_insert/closed_loop.py --batch smoke           # 冒烟（非正式种子）
    $PY sim/tube_insert/closed_loop.py --batch demo --gui      # 开窗口现场看一次真正的闭环（视觉伺服，平面解）
结果写到 output/tube_insert/closed_loop/<批次>.json；--batch demo 另外把过程存成 usd/ 里的事后回放。

控制器能用什么、不能用什么（下面 run_trial() 里分成了两段，一眼能查）：
    能用：这一帧的图像、读回的实际关节角（拍图时刻的 q 和这一刻的 q_now 都传给算法，算法 9eca374 起用 q_now 做延迟补偿；现在跑的是 2c49bd3）、试管上的接触力，以及标定值（相机到末端 T_E_C、码到孔 T_T_H、管尖到相机 T_C_P）和示教值。
    不能用：架子、相机、管尖的真实位姿。它们只在“摆场景”和“评分”两处出现，变量名都带 truth。
三种做法（mode）：
    none    不用视觉：控制器拿到的“码的位姿”是按示教位置算出来的（当作架子没动），其余流程完全一样
    free    视觉伺服，自由解：码的 6 个自由度全由图像定
    plane   视觉伺服，平面解：码面朝向取“架子平放在桌面上”（由关节角算），图像只定位置和绕竖直轴的转角
插入靠机械臂运动和物理接触完成；只有每次试验开始前的复位是直接设关节角。每次试验里架子不动，每次新建一个控制器。
"""
import argparse
import json
import sys
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--batch", default="tune")
parser.add_argument("--gui", action="store_true")
parser.add_argument("--only", type=int, default=None, help="只跑这一批里的第几个试验（调试用）")
args = parser.parse_args()

sys.path.insert(0, str(Path(__file__).resolve().parent))
from isaac_env import Env, ROOT, start_app  # noqa: E402

app = start_app(headless=not args.gui)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(ROOT / "robot"))
import config as c  # noqa: E402
import detect  # noqa: E402
import kin  # noqa: E402
import scene  # noqa: E402
from joint_map import jacobian_to_camera_frame  # noqa: E402
from tube_insert import InsertParams, TubeInsertController  # noqa: E402

OUT = ROOT / "output" / "tube_insert" / "closed_loop"
# 正式批次的种子换过几次，每次都是因为判据或算法改了、旧种子的结果已经看过：
#   20261229：判据第 1 版，那一批作废（output/tube_insert/closed_loop/作废_判据第1版/）；
#   20261230：判据第 2 版 + 算法 06267b3（结果在 output/tube_insert/closed_loop/算法06267b3/）；
#   20270101：判据第 2 版 + 算法 64fce3e（“改之前”，结果在 output/tube_insert/closed_loop/算法64fce3e/）；
#   20270102：判据第 2 版 + 算法 2c49bd3（现在的正式批次）。9eca374 只用调参种子做过冒烟和诊断，没有用过这个种子。
# 20261231、777001、777002 是独立审查用过的，这里不用。
MAIN_SEED, OLD_MAIN_SEED, TUNE_SEED = 20270102, 20270101, 4242
# 专项批次的架子偏差：以前一直用 4243（TUNE_SEED + 1），结果都看过了。现在正式的专项用没用过的 WEAK_SEED；
# 批次名后面加 _old4243 的是用旧种子、只跑平面解，专门和改之前逐次对比，不是独立证据。
WEAK_SEED, OLD_WEAK_SEED = 5150, 4243
N_MAIN = 20


def rot(axis, rad):
    a, b = [(1, 2), (2, 0), (0, 1)]["xyz".index(axis)]
    m = np.eye(4); m[a, a] = m[b, b] = np.cos(rad); m[a, b] = -np.sin(rad); m[b, a] = np.sin(rad)
    return m


def trans(v):
    m = np.eye(4); m[:3, 3] = v
    return m


def random_offsets(seed, n):
    rng = np.random.default_rng(seed)
    return [(float(rng.uniform(-c.OFFSET_XY, c.OFFSET_XY)), float(rng.uniform(-c.OFFSET_XY, c.OFFSET_XY)),
             float(rng.uniform(-c.OFFSET_YAW, c.OFFSET_YAW))) for _ in range(n)]


def tilt_about(direction_deg, angle_deg):
    """绕“水平面内方位角 direction_deg 的那根轴”转 angle_deg。用来给偏差取不同的方向。"""
    return rot("z", np.radians(direction_deg)) @ rot("x", np.radians(angle_deg)) @ rot("z", -np.radians(direction_deg))


def trial(mode, offset, **kw):
    """一次试验的设定。kw 里是“故意加的毛病”，默认都没有。*_dir 是偏差的方向（方位角，度）。"""
    t = dict(mode=mode, offset=list(offset), handeye_trans_mm=0.0, handeye_trans_dir=0.0, handeye_rot_deg=0.0, handeye_rot_dir=0.0,
             extra_delay=0, pair_correct=True, corner_noise_px=0.0, rack_tilt_deg=0.0, rack_tilt_dir=0.0, hide=None, turned=False,
             hole=list(c.TARGET_HOLE), noise_seed=0, label="", tube_calib="derived",
             target_err_mm=0.0, target_err_dir=0.0, no_force=False)
    t.update(kw)
    return t


DIRS = (0.0, 90.0, 180.0, 270.0)


# 图像滞后的处理（见 config.IMAGE_LAG_FRAMES 的说明）。和 64fce3e 逐次对比的旧种子批次（main_oldseed、*_old4243）以及
# 名字以 _legacy 结尾的批次按旧办法跑（不等待、按 1.5 帧配对），这样和改之前只差算法一个因素；其余批次用复测后的办法。
LEGACY_LAG = args.batch == "main_oldseed" or args.batch.endswith(("_old4243", "_legacy"))
LAG_FRAMES = c.IMAGE_LAG_FRAMES_LEGACY if LEGACY_LAG else c.IMAGE_LAG_FRAMES


def build_batch(name):
    if name.endswith("_legacy"):
        return build_batch(name[:-len("_legacy")])
    if name.endswith("_old4243"):          # 旧种子、只跑平面解：和改之前（64fce3e）逐次对比用
        base = name[:-len("_old4243")]
        if base == "delay":                # 延迟的档位这次重新设计了，对比用的照旧设计原样跑
            offs = random_offsets(OLD_WEAK_SEED, 4)
            return ([trial("plane", o, extra_delay=v, pair_correct=True, label=f"+{v}帧 配对正确") for v in (2, 5, 10, 20) for o in offs[:3]]
                    + [trial("plane", o, extra_delay=v, pair_correct=False, label=f"+{v}帧 配对没改") for v in (2, 5, 10, 20) for o in offs[:3]]
                    + [trial("plane", o, extra_delay=5, hide=("time", (2.0, 2.3)), label="+5帧 且靠近途中丢码 0.3 秒") for o in offs[:3]]
                    + [trial("plane", o, extra_delay=5, hide=("depth", 0.02), label="+5帧 且插到 2 厘米后一直丢码") for o in offs[:3]])
        return [t for t in _build(base, OLD_WEAK_SEED) if t["mode"] == "plane"]
    if name.endswith("_diag"):             # 诊断用：架子偏差从调参种子 4242 出，不碰正式种子和专项种子；结果不算正式数字
        return _build(name[:-len("_diag")], TUNE_SEED)
    return _build(name, WEAK_SEED)


def _build(name, weak_seed):
    if name in ("main", "tune"):
        offs = random_offsets(MAIN_SEED if name == "main" else TUNE_SEED, N_MAIN if name == "main" else 4)
        return [trial(m, o, label=f"{i:02d}") for i, o in enumerate(offs) for m in ("none", "free", "plane")]
    if name == "smoke":          # 冒烟：调参种子，确认 q_now 接对了、没有大面积误报 jammed。不是正式结果
        o = random_offsets(TUNE_SEED, 4)
        return ([trial("plane", x, label="平面解") for x in o] + [trial("free", o[0], label="自由解"), trial("none", o[0], label="不用视觉")]
                + [trial("plane", o[1], extra_delay=v, pair_correct=pc, label=f"+{v}帧 配对{'正确' if pc else '没改'}") for v in (10, 20) for pc in (True, False)]
                + [trial("plane", o[2], target_err_mm=2.0, no_force=nf, label=f"目标错2毫米{' 不给力信号' if nf else ''}") for nf in (False, True)])
    if name == "review_block":   # 照搬独立审查（review-tube-insert-6134ad0/output/review/_review_closed_loop.py）的反证批次，设定一字不差
        o = (0.010, -0.015, np.radians(5.0))
        return [trial("plane", o, target_err_mm=e, no_force=nf, label=f"目标错{e:g}毫米{' 不给力信号' if nf else ''}")
                for nf in (False, True) for e in (0.0, 2.0, 5.0, 10.0)]
    if name == "jam_real":       # 真实接触下的卡住判断：给控制器的孔位写错 2 毫米（8 个方向 × 8 种架子偏差），不给力信号 / 给力信号各一组
        o8 = random_offsets(weak_seed + 100, 8)
        return [trial("plane", o, target_err_mm=2.0, target_err_dir=45.0 * i, no_force=nf, label=f"目标错2毫米 {'不给力信号' if nf else '给力信号'}")
                for nf in (True, False) for i, o in enumerate(o8)] + [trial("plane", o, label="正常（孔位没写错）") for o in o8]
    if name == "pairing":        # 核对配对用的记录：正常平面解 3 次 + 额外延迟 10 帧（配对正确 / 没改）各 1 次，由 check_pairing.py 分析
        o = random_offsets(weak_seed + 200, 3)
        return ([trial("plane", x, label="正常") for x in o] + [trial("plane", o[0], extra_delay=10, pair_correct=True, label="+10帧 配对正确"),
                                                              trial("plane", o[0], extra_delay=10, pair_correct=False, label="+10帧 配对没改")])
    if name == "main_oldseed":   # 用算法改之前那批的种子再跑一遍平面解，和改之前逐对比较
        return [trial("plane", o, label=f"{i:02d}") for i, o in enumerate(random_offsets(OLD_MAIN_SEED, N_MAIN))]
    if name == "wrong_hole":     # 核对判据：不用视觉、架子正好挪一个孔距，试管会干净地插进隔壁的孔。这必须判成不合格
        return [trial("none", (c.HOLE_PITCH, 0.0, 0.0), label="挪一个孔距 X"), trial("none", (0.0, c.HOLE_PITCH, 0.0), label="挪一个孔距 Y")]
    offs = random_offsets(weak_seed, 4)          # 暴露毛病的批次：每个方向配一种架子偏差，和正式那批不是同一个种子
    both = ("free", "plane")
    by_dir = list(zip(DIRS, offs))
    if name == "handeye_trans":
        return [trial(m, o, handeye_trans_mm=v, handeye_trans_dir=d, label=f"{v:g}毫米") for v in (0.5, 1.0, 2.0) for m in both for d, o in by_dir]
    if name == "handeye_rot":
        return [trial(m, o, handeye_rot_deg=v, handeye_rot_dir=d, label=f"{v:g}度") for v in (0.5, 1.0, 1.5, 2.0) for m in both for d, o in by_dir]
    # ---- 后来补的批次（协调者看了第一轮手眼专项的数据后要求的）----
    # by_dir2：每个方向再配另一种架子偏差，这样同一档有 8 次，方向和架子偏差不再一一绑死
    by_dir2 = by_dir + list(zip(DIRS, offs[1:] + offs[:1]))
    if name == "handeye_rot_fine":       # 甲（管的位置由手眼推出来），平面解，找界限
        return [trial("plane", o, handeye_rot_deg=v, handeye_rot_dir=d, label=f"甲 {v:g}度") for v in (0.1, 0.2, 0.3, 0.4, 0.5) for d, o in by_dir2]
    if name == "handeye_trans_fine":     # 甲，平面解，找界限
        return [trial("plane", o, handeye_trans_mm=v, handeye_trans_dir=d, label=f"甲 {v:g}毫米") for v in (0.5, 0.75, 1.0) for d, o in by_dir2]
    if name == "handeye_rot_direct":     # 乙（管的位置直接标定、是准的，只有手眼错）
        return ([trial("plane", o, handeye_rot_deg=v, handeye_rot_dir=d, tube_calib="direct", label=f"乙 {v:g}度") for v in (0.5, 1.0, 1.5, 2.0) for d, o in by_dir2]
                + [trial("free", o, handeye_rot_deg=v, handeye_rot_dir=d, tube_calib="direct", label=f"乙 {v:g}度") for v in (0.5, 1.0, 1.5, 2.0) for d, o in by_dir])
    if name == "handeye_trans_direct":   # 乙
        return [trial(m, o, handeye_trans_mm=v, handeye_trans_dir=d, tube_calib="direct", label=f"乙 {v:g}毫米") for v in (0.5, 1.0, 2.0) for m in both for d, o in by_dir]
    if name == "rack_tilt_more":         # 架子倾斜界限附近补到每档 8 次（1.25 度是新加的一档）
        return ([trial("plane", o, rack_tilt_deg=v, rack_tilt_dir=d, label=f"{v:g}度") for v in (1.0, 1.5, 2.0) for d, o in by_dir2[4:]]
                + [trial("plane", o, rack_tilt_deg=1.25, rack_tilt_dir=d, label="1.25度") for d, o in by_dir2])
    if name == "rack_tilt":
        return [trial(m, o, rack_tilt_deg=v, rack_tilt_dir=d, label=f"{v:g}度") for v in (0.5, 1.0, 1.5, 2.0, 3.0) for m in both for d, o in by_dir]
    if name == "combined":      # 手眼转角偏差和架子倾斜叠加（只测平面解）；两者方向相同和相反各两种
        return [trial("plane", o, handeye_rot_deg=v, handeye_rot_dir=d, rack_tilt_deg=v, rack_tilt_dir=d2, label=f"各 {v:g}度")
                for v in (0.5, 1.0) for (d, o), d2 in zip(by_dir, (0.0, 270.0, 0.0, 90.0))]
    o8 = random_offsets(weak_seed + 300, 8)      # 延迟类批次每档 8 次，用 8 种不同的架子偏差
    if name == "delay":         # 从 +0 开始加密；配对正确 / 配对没改 各 8 档 × 8 次
        return [trial("plane", o, extra_delay=v, pair_correct=pc, label=f"+{v}帧 配对{'正确' if pc else '没改'}")
                for pc in (True, False) for v in (0, 2, 5, 8, 10, 12, 15, 20) for o in o8]
    if name == "delay_more":    # 配对正确的继续往上加到 +40 帧，看从哪里开始失败；另加延迟时丢码的两种
        return ([trial("plane", o, extra_delay=v, pair_correct=True, label=f"+{v}帧 配对正确") for v in (25, 30, 35, 40) for o in o8]
                + [trial("plane", o, extra_delay=5, hide=("time", (2.0, 2.3)), label="+5帧 且靠近途中丢码 0.3 秒") for o in o8[:4]]
                + [trial("plane", o, extra_delay=5, hide=("depth", 0.02), label="+5帧 且插到 2 厘米后一直丢码") for o in o8[:4]])
    if name == "delay_noise":   # 延迟叠加角点噪声（配对正确）
        return [trial("plane", o, extra_delay=v, pair_correct=True, corner_noise_px=n, noise_seed=k, label=f"+{v}帧 加 {n:g} 像素")
                for v in (5, 10, 20) for n in (0.3, 0.5) for k, o in enumerate(o8)]
    if name == "noise":
        return [trial(m, o, corner_noise_px=v, noise_seed=k, label=f"{v:g}像素") for v in (0.1, 0.3, 0.5, 1.0) for m in both
                for k, o in enumerate(offs[:3])]
    if name == "occlusion":
        cases = [("一开始就看不到", ("from_start", None)), ("靠近途中挡 0.3 秒", ("time", (2.0, 2.3))), ("靠近途中挡 1 秒", ("time", (2.0, 3.0))),
                 ("对准后、下插前挡住", ("phase", "align_end")), ("开始下插后一直挡住", ("phase", "insert")),
                 ("插到 2 厘米后一直挡住", ("depth", 0.02))]
        out = [trial("plane", o, hide=h, label=lab) for lab, h in cases for o in offs[:3]]
        return out + [trial("plane", o, turned=True, hole=[1, 0], label="架子掉头放（试管挡在相机和码之间）") for o in offs[:3]]
    if name == "demo":
        return [trial("plane", (0.022, -0.026, np.radians(8.0)), label="demo")]
    raise SystemExit(f"不认识的批次 {name}")


def tip_truth(env, T_W_H_truth):
    """真值：管尖相对孔的横向距离、进孔深度、管轴和孔轴的夹角、管壁到孔壁的最小余量。只用来记录和评分。"""
    T = np.linalg.inv(T_W_H_truth) @ env.truth()["T_W_P"]
    return float(np.hypot(T[0, 3], T[1, 3])), float(T[2, 3]), float(np.arccos(np.clip(T[2, 2], -1, 1))), float(c.wall_clearance(T))


def longest_run(mask):
    best = run = 0
    for m in mask:
        run = run + 1 if m else 0
        best = max(best, run)
    return best


def run_trial(env, cfg, record_images=None):
    # ================= 摆场景：用真值的地方 =================
    yaw_extra = np.pi if cfg["turned"] else 0.0
    T_W_T_truth = c.rack_pose(cfg["offset"][0], cfg["offset"][1], cfg["offset"][2] + yaw_extra)
    if cfg["rack_tilt_deg"]:                        # 架子绕过自己几何中心的一根水平轴歪一个角度，控制器不知道
        T_W_T_truth = T_W_T_truth @ trans(c.RACK_CENTER_T) @ tilt_about(cfg["rack_tilt_dir"], cfg["rack_tilt_deg"]) @ trans(-c.RACK_CENTER_T)
    T_T_H = c.hole_in_tag(*cfg["hole"])
    T_W_H_truth = T_W_T_truth @ T_T_H
    safe_q = kin.ik(c.end_pose_over(c.HOLE_W_NOMINAL, 0.30), kin.Q_SEED)[0]
    # 起点和示教值：架子没被挪动时这个孔的位置（掉头放的情况下，示教时也是掉头的）
    T_W_T_taught = c.rack_pose(0.0, 0.0, yaw_extra)
    hole_taught = (T_W_T_taught @ T_T_H)[:3, 3]
    q_start = kin.ik(c.end_pose_over(hole_taught, c.START_CAM_HEIGHT), kin.Q_SEED)[0]
    env.teleport(safe_q); env.step(1, render=False)
    env.set_rack(T_W_T_truth)
    env.teleport(q_start); env.step(15)             # 复位：直接设关节角。之后只发关节速度指令

    # ================= 控制器这一侧：只有标定值、示教值和每帧的观测 =================
    # 手眼标定偏差：控制器以为的相机位姿 = 真的相机位姿再偏一点（平移在相机的 XY 平面里，转角绕相机 XY 平面里的一根轴）
    d = np.radians(cfg["handeye_trans_dir"])
    T_E_C_ctrl = (c.T_E_C @ trans([cfg["handeye_trans_mm"] / 1000 * np.cos(d), cfg["handeye_trans_mm"] / 1000 * np.sin(d), 0])
                  @ tilt_about(cfg["handeye_rot_dir"], cfg["handeye_rot_deg"]))
    # 试管在相机系里的位姿，两种来源：
    #   derived（甲）：没有单独标定管尖，由“管尖在法兰系里的位置（准的）”和手眼标定推出来 —— 手眼错了它跟着错；
    #   direct （乙）：直接在相机系里标定出来（比如从画面里量），是准的，不受手眼偏差影响。
    # 手眼偏差为 0 时两种完全一样（正式那 60 次就是这样）。
    tube_in_cam = c.Rt(c.T_C_P) if cfg["tube_calib"] == "direct" else c.Rt(np.linalg.inv(T_E_C_ctrl) @ c.T_E_P)
    # target_err：故意把给控制器的孔位置写错（码面内偏一点），用来看真实接触下的保护。正常批次里是 0
    e = np.radians(cfg["target_err_dir"])
    hole_in_tag = c.Rt(T_T_H @ trans([cfg["target_err_mm"] / 1000 * np.cos(e), cfg["target_err_mm"] / 1000 * np.sin(e), 0]))
    ctrl = TubeInsertController(InsertParams(**c.INSERT_PARAMS))
    rng = np.random.default_rng(1000 + cfg["noise_seed"])
    lag = LAG_FRAMES + (cfg["extra_delay"] if cfg["pair_correct"] else 0)      # 认为图像比关节角晚多少帧
    q_hist, img_hist = [env.q()], []
    log = {k: [] for k in ("t", "phase", "seen", "lat_est", "depth_est", "tilt_est", "lat_truth", "depth_truth", "tilt_truth",
                           "clearance", "force", "sigma_min", "q", "scale", "limit_kind", "tag_t", "q_img", "fk_err",
                           "lat_mouth_est", "paused", "axial_cmd", "jam_n", "jam_cmd_sum", "jam_act_sum")}
    out, k, over_count, force_fail, hidden_since = None, 0, 0, False, None
    insert_entry, t_wall = None, time.time()
    while True:
        # ---- 观测：图像、关节角、接触力 ----
        image = env.wrist_image()
        q_now = env.q()
        q_hist.append(q_now)
        f_cam = env.contact_force_cam(q_now)
        img_hist.append(image)
        image = img_hist[max(0, len(img_hist) - 1 - cfg["extra_delay"])]          # 故意加的图像延迟
        # 和图像配对的关节角：lag 帧之前的，前后两帧之间线性插值
        idx = len(q_hist) - 1 - lag
        lo = int(np.clip(np.floor(idx), 0, len(q_hist) - 1)); hi = min(lo + 1, len(q_hist) - 1)
        q_img = q_hist[lo] + (q_hist[hi] - q_hist[lo]) * float(np.clip(idx - lo, 0, 1))
        # ---- 故意挡住码（把整张图涂成灰色，检测自然失败）----
        phase_now = out.phase if out is not None else "approach"
        hide = cfg["hide"]
        hidden = False
        if hide is not None:
            kind, val = hide
            t_now = k * c.CONTROL_DT
            if kind == "from_start":
                hidden = True
            elif kind == "time":
                hidden = val[0] <= t_now < val[1]
            elif kind == "phase" and val == "insert":
                hidden = hidden_since is not None or phase_now == "insert"
            elif kind == "phase" and val == "align_end":
                hidden = hidden_since is not None or (phase_now == "align" and out.hold_count >= 5)
            elif kind == "depth":
                hidden = hidden_since is not None or (phase_now == "insert" and out.depth >= val)
            if hidden and hidden_since is None:
                hidden_since = t_now
        if hidden:
            image = np.full_like(image, 128)
        # ---- 检测 ----
        T_W_C_ctrl = kin.fk(q_img) @ T_E_C_ctrl                                     # 由关节角和（可能有偏差的）手眼标定算出来的相机位姿
        noise = (cfg["corner_noise_px"], rng) if cfg["corner_noise_px"] else None
        if cfg["mode"] == "none":
            tag_in_cam = c.Rt(np.linalg.inv(T_W_C_ctrl) @ T_W_T_taught)              # 不看图：当作架子在示教位置
        elif cfg["mode"] == "plane":
            tag_in_cam = detect.detect_tag(image, tag_normal_in_cam=T_W_C_ctrl[:3, :3].T @ [0.0, 0.0, 1.0], corner_noise=noise).Rt()
        else:
            tag_in_cam = detect.detect_tag(image, corner_noise=noise).Rt()
        # ---- 控制器 ----
        T_W_E = kin.fk(q_img)
        J = jacobian_to_camera_frame(kin.jacobian(q_img), T_W_C_ctrl[:3, :3], T_W_C_ctrl[:3, 3] - T_W_E[:3, 3])
        out = ctrl.step(tag_in_cam, hole_in_tag, tube_in_cam, J, q_img, c.Q_MIN, c.Q_MAX, c.JOINT_VEL_LIMIT, c.CONTROL_DT, contact_force=None if cfg["no_force"] else f_cam, q_now=q_now)      # q_img / J：拍图时刻；q_now：这一刻读回的
        env.command(out.qd)
        # ---- 记录（真值只进日志，不回到上面）----
        lat_t, depth_t, tilt_t, clear_t = tip_truth(env, T_W_H_truth)
        f_norm = float(np.linalg.norm(f_cam))
        over_count = over_count + 1 if f_norm > c.SUCCESS["force_max"] else 0
        force_fail = force_fail or over_count >= c.SUCCESS["force_frames"]
        if insert_entry is None and out.phase == "insert":
            insert_entry = {"t": k * c.CONTROL_DT, "lateral_mm": lat_t * 1000, "tilt_deg": float(np.degrees(tilt_t)),
                            "lateral_est_mm": out.lateral * 1000, "tilt_est_deg": float(np.degrees(out.tilt))}
        for key, val in zip(log, (k * c.CONTROL_DT, out.phase, bool(out.tag_seen), out.lateral, out.depth, out.tilt, lat_t, depth_t, tilt_t,
                                  clear_t if np.isfinite(clear_t) else None, f_norm, out.joint.sigma_min, q_now.tolist(),
                                  out.joint.scale, out.joint.limiting_kind,
                                  # 下面三项只给 check_pairing.py 核对配对用：检测到的码在相机里的位置、传给 step 的 q、
                                  # 以及“用 q_now 算的末端位置”和物理引擎里末端真实位置之差（证明 q_now 是这一刻的）
                                  None if tag_in_cam is None else np.asarray(tag_in_cam[1]).tolist(), q_img.tolist(),
                                  float(np.linalg.norm(kin.fk(q_now)[:3, 3] - env.truth()["T_W_E"][:3, 3])),
                                  # 下面几项是从控制器对象里读出来的内部量（只读，不改 robot/），诊断卡住判断用：
                                  # 孔口处的估计横向偏差、是否处于横向暂停、这一帧发出的指令对应的管尖下降量（没发下降指令是 None）、
                                  # jammed 判断窗口里的帧数、指令下降量之和、实际下降量之和（这一帧判断时用的值）
                                  out.lateral_mouth, bool(ctrl.paused), None if ctrl._axial_cmd is None else ctrl._axial_cmd[0],
                                  len(ctrl._jam), float(sum(a for a, _ in ctrl._jam)), float(sum(b for _, b in ctrl._jam)))):
            log[key].append(val)
        if record_images is not None and k % 5 == 0:
            record_images.append((k, image.copy(), env.closeup_image(), env.overview_image()))
        if out.status != "running" or k * c.CONTROL_DT > c.SUCCESS["time_max"] + 5.0:
            break
        env.step(1)
        k += 1
    t_end = k * c.CONTROL_DT
    env.command(np.zeros(c.N_JOINTS)); env.step(25)          # 停稳 0.5 秒再量最终状态
    f_norm = float(np.linalg.norm(env.contact_force_world()))

    # ================= 评分：用真值的地方 =================
    lat_t, depth_t, tilt_t, _ = tip_truth(env, T_W_H_truth)
    S = c.SUCCESS
    forces = np.array(log["force"])
    clear = np.array([v for v in log["clearance"] if v is not None])
    min_clear = float(clear.min()) if len(clear) else None
    touch_run = longest_run(forces >= c.CONTACT_TOUCH)
    done = out.status == S["status"]
    checks = {"depth": bool(S["depth_min"] <= depth_t <= S["depth_max"]), "tilt": bool(tilt_t <= S["tilt_max"]), "force": not force_fail,
              "time": bool(t_end <= S["time_max"]), "clearance": bool(min_clear is None or min_clear >= S["clearance_min"]),
              "no_sustained_contact": bool(touch_run < S["sustained_frames"])}
    touched = bool(forces.max() >= c.CONTACT_TOUCH)
    if not done:
        category = "failed"
    elif not all(checks.values()):
        category = "done_but_bad"
    else:
        category = "brief_contact" if touched else "clean"
    sig = np.array([v for v in log["sigma_min"] if v > 0])
    ins = [i for i, ph in enumerate(log["phase"]) if ph == "insert"]
    res = {**cfg, "status": out.status, "reason": out.reason, "final_phase": out.phase, "retreated": bool(out.retreated),
           "category": category, "success": category in ("clean", "brief_contact"), "checks": checks,
           "depth_ok_contact_under_threshold": bool(done and checks["depth"] and touched and not force_fail),
           "time_s": t_end, "final_depth_mm": depth_t * 1000, "final_lateral_mm": lat_t * 1000, "final_tilt_deg": float(np.degrees(tilt_t)),
           "max_force_N": float(forces.max()), "final_force_N": f_norm, "longest_contact_frames": int(touch_run),
           "min_clearance_mm": None if min_clear is None else min_clear * 1000,
           "max_force_insert_N": float(forces[ins].max()) if ins else None,
           "max_tilt_insert_deg": float(np.degrees(np.max(np.array(log["tilt_truth"])[ins]))) if ins else None,
           # 退回的情况：有没有退到位（retreated）、退回途中的最大力、退了多少帧；最终位置看 final_depth_mm（负数 = 在孔口上方）
           "retreat_frames": int(sum(ph == "retreat" for ph in log["phase"])),
           "max_force_retreat_N": float(max((f for f, ph in zip(log["force"], log["phase"]) if ph == "retreat"), default=0.0)),
           "depth_at_fail_mm": float(max(log["depth_truth"]) * 1000),
           # 限速 / 限位保护有没有起作用：算法每步的缩放系数 scale（1 = 没被压低）
           "scale_min": float(min(log["scale"])), "scale_lt1_frames": int(sum(v < 1.0 - 1e-9 for v in log["scale"])),
           "limit_kinds": sorted({k for k, v in zip(log["limit_kind"], log["scale"]) if v < 1.0 - 1e-9}),
           # 第一次碰到（> 0.2 牛）的时刻，到算法转入退回 / 结束的时刻
           "first_contact_t": next((t for t, f in zip(log["t"], log["force"]) if f >= c.CONTACT_TOUCH), None),
           "fail_t": next((t for t, ph in zip(log["t"], log["phase"]) if ph in ("retreat", "failed")), None),
           "max_force_before_fail_N": float(max((f for f, ph in zip(log["force"], log["phase"]) if ph not in ("retreat", "failed", "done")), default=0.0)),
           "max_force_retreat_after2_N": float(max(([f for f, ph in zip(log["force"], log["phase"]) if ph == "retreat"][2:]), default=0.0)),
           "insert_entry": insert_entry, "sigma_min_min": float(sig.min()) if len(sig) else None,
           "sigma_min_median": float(np.median(sig)) if len(sig) else None,
           "frames": k + 1, "seen_ratio": float(np.mean(log["seen"])), "hidden_since": hidden_since,
           "wall_s": time.time() - t_wall, "T_W_T_truth": T_W_T_truth.tolist()}
    return res, log


CATEGORY = {"clean": "成功(无接触)", "brief_contact": "成功(短暂接触)", "done_but_bad": "报done但不合格", "failed": "报failed"}

def lag_check(env, demo=False):
    """很短的滞后抽查（不经过控制器）：架子放回示教位置，相机在悬停高度沿世界 Y 匀速走 30 帧、停一下、再走回来，每帧 1 毫米。
    每帧的顺序和闭环一样（读图 → 读关节角 → 检测 → 发指令 → step）。用真值算每一帧画面晚了几帧，正反向平均消掉检测偏差。
    算法和 measure_lag.py 的 A 法一样。每个批次开头、结尾各做一次，结果和批次存在一起；真值只用来评这一项。"""
    T_W_T = c.rack_pose()
    env.teleport(kin.ik(c.end_pose_over(c.HOLE_W_NOMINAL, 0.30), kin.Q_SEED)[0]); env.step(1, render=False); env.set_rack(T_W_T)
    env.teleport(kin.ik(c.end_pose_over(c.HOLE_W_NOMINAL + np.array([0.0, -0.015, 0.0]), c.CAM_ABOVE_TIP + c.HOVER_HEIGHT), kin.Q_SEED)[0]); env.step(15)
    per, n, t_wall, count = {1.0: [], -1.0: []}, 30, time.time(), 0
    for direction in (1.0, -1.0):
        prev = None
        for k in range(n + 10):
            image = env.wrist_image()
            if demo:
                env.overview_image(); env.closeup_image()
            q_now = env.q()
            env.contact_force_cam(q_now)
            T_W_C = kin.fk(q_now) @ c.T_E_C
            det = detect.detect_tag(image, tag_normal_in_cam=T_W_C[:3, :3].T @ [0.0, 0.0, 1.0])
            truth_t = env.truth()["T_C_T"][:3, 3]
            if prev is not None and 8 <= k < n and det.found:
                step = truth_t - prev
                per[direction].append(float((truth_t - np.asarray(det.t)) @ step / (step @ step)))
            prev = truth_t
            twist = np.r_[0.0, 0.05 * direction, 0.0, 0.0, 0.0, 0.0] if k < n else np.zeros(6)
            env.command(np.linalg.pinv(kin.jacobian(q_now)) @ twist)
            env.step(1); count += 1
    env.command(np.zeros(c.N_JOINTS)); env.step(5)
    vals = np.array(per[1.0] + per[-1.0])
    mean = (np.mean(per[1.0]) + np.mean(per[-1.0])) / 2
    hist = np.bincount(np.clip(np.round(vals).astype(int), 0, 5), minlength=6).tolist()
    expect = round(LAG_FRAMES)
    # 合格：平均值离整数帧不到 0.1，而且每一帧取整后都是这个帧数。旧办法的对比批次本来就在 1、2 帧之间跳，只记录、不判
    ok = None if LEGACY_LAG else bool(abs(mean - LAG_FRAMES) < 0.1 and hist[expect] == len(vals))
    return {"mean_frames": float(mean), "forward": float(np.mean(per[1.0])), "backward": float(np.mean(per[-1.0])), "frames": len(vals),
            "hist_0_to_5": hist, "ms_per_frame": (time.time() - t_wall) / count * 1000, "ok": ok}


def algorithm_commit():
    import subprocess
    return subprocess.run(["git", "log", "-1", "--format=%h", "--", "robot/"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    trials = build_batch(args.batch)
    if args.only is not None:
        trials = [trials[args.only]]
    demo = args.batch == "demo"
    env = Env(app, ROOT / "usd" / "tube_insert_scene.usda", overview_res=(1280, 720) if demo else None)
    # 演示那一批多渲染两个相机，25 毫秒时抽查出现过个别帧晚 2 帧，所以等 50 毫秒
    GAP = 0.0 if LEGACY_LAG else 0.05 if demo else c.RENDER_MIN_GAP
    env.min_gap = GAP
    lag_start = lag_check(env, demo)
    print(f"[loop] 滞后抽查（开头）：{lag_start}", flush=True)
    results, t0 = [], time.time()
    for i, cfg in enumerate(trials):
        frames = [] if demo else None
        res, log = run_trial(env, cfg, record_images=frames)
        results.append({"result": res, "log": log})
        e = res["insert_entry"]
        bad = "、".join(k for k, v in res["checks"].items() if not v)
        print(f"[loop] {args.batch} {i + 1}/{len(trials)} {cfg['mode']:5s} {cfg['label']} 偏差 ({cfg['offset'][0] * 1000:+.0f}, {cfg['offset'][1] * 1000:+.0f} 毫米, "
              f"{np.degrees(cfg['offset'][2]):+.1f} 度) -> {CATEGORY[res['category']]}  状态 {res['status']} {res['reason']}"
              + (f" 不满足：{bad}" if res["category"] == "done_but_bad" else "")
              + f"  用时 {res['time_s']:.1f} 秒  最终进孔 {res['final_depth_mm']:.2f} 毫米  倾角 {res['final_tilt_deg']:.2f} 度  最大接触力 {res['max_force_N']:.2f} 牛"
              + (f"  最小余量 {res['min_clearance_mm']:.2f} 毫米" if res["min_clearance_mm"] is not None else "")
              + (f"  下插前横向 {e['lateral_mm']:.2f} 毫米 倾角 {e['tilt_deg']:.2f} 度" if e else "  没有进入下插")
              + (f"  sigma_min 最小 {res['sigma_min_min']:.3f}" if res["sigma_min_min"] else ""), flush=True)
        if demo:
            shots = OUT / "demo_frames"
            shots.mkdir(exist_ok=True)
            for old in shots.glob("*.jpg"):
                old.unlink()
            for k, wrist, close, over in frames:
                row = np.hstack([cv2.resize(over, (960, 540)), cv2.resize(close, (960, 540))])
                wrist_big = cv2.resize(wrist, (720, 540))
                canvas = np.vstack([row, np.hstack([wrist_big, np.full((540, 1200, 3), 30, np.uint8)])])
                phase = log["phase"][k]
                for j, text in enumerate([f"t = {k * c.CONTROL_DT:5.2f} s   phase: {phase}", f"true lateral {log['lat_truth'][k] * 1000:6.2f} mm",
                                          f"true depth   {log['depth_truth'][k] * 1000:6.2f} mm (hole mouth = 0)", f"true tilt    {np.degrees(log['tilt_truth'][k]):6.2f} deg",
                                          f"contact force {log['force'][k]:5.2f} N", f"tag seen: {log['seen'][k]}"]):
                    cv2.putText(canvas, text, (760, 600 + 60 * j), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (230, 230, 230), 2)
                cv2.imwrite(str(shots / f"{k:05d}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
            q_frames = [np.array(q) for q in log["q"]]
            path = ROOT / "usd" / "tube_insert_closed_loop_replay.usda"
            scene.bake_playback(path, np.array(res["T_W_T_truth"]), q_frames + [q_frames[-1]] * 50, "./textures/tag36h11_0.png")
            print(f"[loop] 事后回放写到 {path}（{len(q_frames) + 50} 帧）；画面在 {shots}", flush=True)
    lag_end = lag_check(env, demo)
    print(f"[loop] 滞后抽查（结尾）：{lag_end}", flush=True)
    lag_ok = None if LEGACY_LAG else bool(lag_start["ok"] and lag_end["ok"])
    name = args.batch if lag_ok is not False or args.only is not None else args.batch + ".滞后不合格"       # 不合格的另存，这个批次要重跑
    (OUT / f"{name}.json").write_text(json.dumps({"batch": args.batch, "lag_check": {"start": lag_start, "end": lag_end, "ok": lag_ok}, "params": c.INSERT_PARAMS, "success_criteria": c.SUCCESS,
                                                        "image_lag_frames": LAG_FRAMES, "render_min_gap_s": GAP, "algorithm": algorithm_commit(), "q_now_passed": True, "trials": results}, ensure_ascii=False))
    n_ok = sum(r["result"]["success"] for r in results)
    n_bad = sum(r["result"]["category"] == "done_but_bad" for r in results)
    print(f"[loop] {args.batch}: {len(results)} 次，成功 {n_ok} 次，报 done 但不合格 {n_bad} 次，用时 {time.time() - t0:.0f} 秒；写到 {OUT / (name + '.json')}；滞后抽查 {'合格' if lag_ok else '不合格' if lag_ok is False else '不判（旧办法）'}", flush=True)
    if args.gui:
        print("[loop] 试验跑完了，关窗口退出", flush=True)
        while app.is_running():
            app.update()
    app.close()
