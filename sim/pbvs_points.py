"""阶段 3：PBVS 的纯数值仿真，和 IBVS 放在一起对比。

场景、初始位姿、增益、步长全部直接从 sim/ibvs_points.py 里拿，保证和阶段 2 完全一样：
一个自由飞的相机，看着世界里固定的 4 个点（边长 0.2 米的正方形）。

比较三种控制律
- IBVS                    robot/ibvs.py 的 control()
- PBVS control            robot/pbvs.py 的 control()         相机在空间里走直线
- PBVS control_target     robot/pbvs.py 的 control_target()  目标原点在画面里走直线

情况
1. 一般情况，位姿用真值
2. 绕光轴转 150 度，位姿用真值
3. 一般情况，标定偏差：相机焦距被估大 5%，位姿由 4 个点的画面坐标算出来（PnP）
4. 一般情况，画面噪声：每个点的画面坐标加 1 像素（标准差）的随机噪声，位姿同样由 PnP 算
5. 专门搜出来的起点：用来看 PBVS 的 4 个点会不会跑出画面

视场范围（自己定的，用来判断“点有没有跑出画面”）
    640×480 像素、焦距 500 像素的相机：水平视场约 65 度，竖直约 51 度。
    换成归一化画面坐标就是 |x| <= 0.64、|y| <= 0.48。
    阶段 2 的一般情况起点里最靠边的点在 x = -0.54，在这个范围以内。

运行（在项目根目录）：
    /home/wanggp/wanggp/project/g1_isaacsim/.venv-isaacsim6/bin/python sim/pbvs_points.py
图片存到 docs/图/阶段3_pbvs对比.png。
"""
import os

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

# 场景全部沿用阶段 2（ibvs_points 里也已经把 robot/ 加进了搜索路径、设好了中文字体）
import ibvs_points as stage2
from ibvs_points import DT, STEPS, GAIN, SQUARE, R_GOAL, T_GOAL, XY_GOAL, Z_GOAL, ROOT, rot, exp_rot, to_cam
import ibvs  # noqa: E402
import pbvs  # noqa: E402

# ---------- 相机模型（只用来定视场范围和把像素噪声换成归一化坐标） ----------
IMG_W, IMG_H, FOCAL_PX = 640, 480, 500.0
FOV_X, FOV_Y = IMG_W / 2 / FOCAL_PX, IMG_H / 2 / FOCAL_PX   # 0.64, 0.48

FOCAL_SCALE_BIAS = 1.05   # 情况 3：以为的焦距 = 真实焦距 × 1.05
NOISE_PX = 1.0            # 情况 4：画面坐标噪声的标准差（像素）
TAIL = 100                # 统计“稳下来以后”的抖动时，取最后 100 步（2 秒）

LAWS = {
    "ibvs": ("IBVS", "#257de0"),
    "control": ("PBVS control", "#f47230"),
    "target": ("PBVS control_target", "#00b894"),
    "control_taught": ("PBVS control（目标位姿也用示教）", "#f2a600"),
}
INK, INK2 = "#191919", "#666666"


def true_pose(R, t):
    """目标坐标系就取世界坐标系：返回它在相机里的真实位姿 (R_co, t_co)。"""
    return R.T, -R.T @ t


def estimate_pose(xy):
    """由 4 个点的归一化画面坐标估计目标在相机里的位姿（OpenCV 的 solvePnP，迭代法）。

    没用专门的平面解法 SOLVEPNP_IPPE：相机正对着正方形时（也就是目标处）它给出的姿态是错的。"""
    ok, rvec, tvec = cv2.solvePnP(SQUARE, np.ascontiguousarray(xy, dtype=float), np.eye(3), None,
                                  flags=cv2.SOLVEPNP_ITERATIVE)
    assert ok, "PnP 失败"
    return cv2.Rodrigues(rvec)[0], tvec.ravel()


GOAL_POSE = true_pose(R_GOAL, T_GOAL)   # “目标在相机正前方 0.5 米”这个按米写死的目标位姿


def run(R0, t0, law, depth="true", pose="true", focal_scale=1.0, noise_px=0.0, seed=0):
    """闭环跑一次，返回记录。

    law: 'ibvs' / 'control' / 'target' / 'control_taught'
    depth: IBVS 用的深度，'true' 真实深度，'goal' 一直用目标处的 0.5 米
    pose: PBVS 用的位姿，'true' 真值，'pnp' 由（可能带偏差和噪声的）画面坐标估出来
    focal_scale: 以为的焦距 / 真实焦距。不是 1 时，量到的归一化坐标整体缩放了 1/focal_scale
    noise_px: 画面坐标噪声的标准差（像素）
    """
    rng = np.random.default_rng(seed)
    R, t = R0.copy(), t0.copy()
    # 示教得到的目标：把相机放在目标处，用同一台（标定有偏差的）相机看一眼
    xy_goal_taught = XY_GOAL / focal_scale
    pose_goal_taught = estimate_pose(xy_goal_taught)
    log = {k: [] for k in ("xy", "pos", "rot", "vel", "err", "pos_err", "ang_err")}
    for _ in range(STEPS):
        P = to_cam(R, t, SQUARE)
        if np.any(P[:, 2] <= 0.01):
            break  # 点跑到相机后面了
        xy = ibvs.project(P)                                   # 真实的画面坐标，用来记录和判断出没出画面
        xy_meas = xy / focal_scale + rng.normal(size=xy.shape) * noise_px / (FOCAL_PX * focal_scale)
        if law == "ibvs":
            Z = P[:, 2] if depth == "true" else Z_GOAL
            vel, e = ibvs.control(xy_meas, xy_goal_taught, Z, GAIN)
        else:
            cur = true_pose(R, t) if pose == "true" else estimate_pose(xy_meas)
            if law == "control":
                vel, e = pbvs.control(*pbvs.relative_pose_from_target(*cur, *GOAL_POSE), GAIN)
            elif law == "control_taught":
                vel, e = pbvs.control(*pbvs.relative_pose_from_target(*cur, *pose_goal_taught), GAIN)
            else:
                vel, e = pbvs.control_target(*cur, *GOAL_POSE, GAIN)
        R_rel, t_rel = pbvs.relative_pose(R, t, R_GOAL, T_GOAL)  # 真实的位姿偏差，只用来评价
        log["xy"].append(xy)
        log["pos"].append(t.copy())
        log["rot"].append(R.copy())   # 相机姿态，给 sim/bake_usd.py 导出动画用
        log["vel"].append(vel)
        log["err"].append(e)
        log["pos_err"].append(np.linalg.norm(t_rel))
        log["ang_err"].append(np.degrees(np.linalg.norm(pbvs.matrix_to_rotvec(R_rel))))
        # 相机按自己坐标系里的速度走一小步（和 ibvs_points.py 的顺序相同）
        t = t + R @ vel[:3] * DT
        R = R @ exp_rot(vel[3:] * DT)
    return {k: np.array(v) for k, v in log.items()}


def line_deviation(path):
    """一串点偏离“起点到终点的直线”最远有多少。"""
    d = path[-1] - path[0]
    if np.linalg.norm(d) < 1e-12:
        return np.linalg.norm(path - path[0], axis=1).max()
    d = d / np.linalg.norm(d)
    off = path - path[0]
    return np.linalg.norm(off - np.outer(off @ d, d), axis=1).max()


def fov_usage(xy):
    """(最靠边的点用掉了视场的多少，>1 就是出了画面；有点在画面外的步数)。"""
    ratio = np.maximum(np.abs(xy[..., 0]) / FOV_X, np.abs(xy[..., 1]) / FOV_Y)
    return ratio.max(), int((ratio.max(axis=1) > 1).sum())


def report(label, log, tail=False):
    used, steps_out = fov_usage(log["xy"])
    path_len = np.linalg.norm(np.diff(log["pos"], axis=0), axis=1).sum()
    if log["err"].shape[1] == 8:
        own = f"画面误差 {np.linalg.norm(log['err'][0]):.3f} -> {np.linalg.norm(log['err'][-1]):.2e}"
    else:
        own = (f"控制器自己看到的误差 位置 {np.linalg.norm(log['err'][0, :3]) * 1000:.1f} -> "
               f"{np.linalg.norm(log['err'][-1, :3]) * 1000:.3f} 毫米, "
               f"角度 {np.degrees(np.linalg.norm(log['err'][0, 3:])):.1f} -> "
               f"{np.degrees(np.linalg.norm(log['err'][-1, 3:])):.3f} 度")
    print(f"  {label}: 步数 {len(log['pos'])}, {own}\n"
          f"      真实最终偏差 位置 {log['pos_err'][-1] * 1000:.3f} 毫米 / 角度 {log['ang_err'][-1]:.3f} 度, "
          f"高度 {log['pos'][:, 2].min():.3f} ~ {log['pos'][:, 2].max():.3f} 米（最后 {log['pos'][-1, 2]:.4f}）, "
          f"相机路程 {path_len:.3f} 米, 路线偏离直线 {line_deviation(log['pos']) * 1000:.3f} 毫米\n"
          f"      最靠边的点用掉视场 {used * 100:.0f}%, 有点在画面外的步数 {steps_out}")
    if tail:
        pe, v = log["pos_err"][-TAIL:], log["vel"][-TAIL:]
        print(f"      最后 {TAIL * DT:.0f} 秒: 真实位置偏差 均方根 {np.sqrt((pe ** 2).mean()) * 1000:.3f} 毫米 / "
              f"最大 {pe.max() * 1000:.3f} 毫米, 角度偏差 最大 {log['ang_err'][-TAIL:].max():.3f} 度, "
              f"速度指令 平移均方根 {np.sqrt((v[:, :3] ** 2).sum(1).mean()) * 1000:.3f} 毫米/秒 / "
              f"转动均方根 {np.degrees(np.sqrt((v[:, 3:] ** 2).sum(1).mean())):.3f} 度/秒")
        if log["err"].shape[1] == 6:
            e = log["err"][-TAIL:]
            print(f"      最后 {TAIL * DT:.0f} 秒: 控制器自己看到的误差（单帧位姿估计的抖动） "
                  f"位置均方根 {np.sqrt((e[:, :3] ** 2).sum(1).mean()) * 1000:.3f} 毫米 / "
                  f"角度均方根 {np.degrees(np.sqrt((e[:, 3:] ** 2).sum(1).mean())):.3f} 度")


def find_fov_case(seed=1, tries=20000):
    """随机找一个起点：起点时 4 个点都在画面里（留 10% 的边），但 PBVS control 走到一半有点出了画面。

    在候选里挑出画面最多的那个。只是为了演示“会不会出画面”，不是典型情况。
    """
    rng = np.random.default_rng(seed)
    best, valid, out = None, 0, 0
    for _ in range(tries):
        t0 = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(0.3, 0.8)])
        R0 = R_GOAL @ pbvs.rotvec_to_matrix(rng.uniform(-1, 1, 3) * np.radians([40, 40, 170]))
        P = to_cam(R0, t0, SQUARE)
        if np.any(P[:, 2] <= 0.05) or fov_usage(ibvs.project(P)[None])[0] > 0.9:
            continue
        # 真值位姿下 control 的路线有解析形式：位置走直线、姿态匀速转，都按 exp(-λt) 衰减
        R_rel, t_rel = pbvs.relative_pose(R0, t0, R_GOAL, T_GOAL)
        w = pbvs.matrix_to_rotvec(R_rel)
        worst = 0.0
        for a in np.linspace(1, 0, 40):
            Ra, ta = R_GOAL @ pbvs.rotvec_to_matrix(a * w), T_GOAL + R_GOAL @ (a * t_rel)
            Pa = to_cam(Ra, ta, SQUARE)
            if np.any(Pa[:, 2] <= 0.05):
                worst = np.inf
                break
            worst = max(worst, fov_usage(ibvs.project(Pa)[None])[0])
        valid += 1
        out += worst > 1
        if np.isfinite(worst) and (best is None or worst > best[0]):
            best = (worst, R0, t0)
    print(f"随机起点搜索：{valid} 个起点时 4 个点都在画面内（留 10% 边），"
          f"其中 {out} 个（{out / valid * 100:.1f}%）用 PBVS control 走到一半会有点出画面或跑到相机后面")
    return best[1], best[2]


def draw_row(axes, title, logs, start_xy):
    """一行 5 张图：相机空间轨迹 | 三种控制律各自的画面路线 | 相机高度。"""
    ax = axes[0]
    for law, log in logs.items():
        name, color = LAWS[law]
        ax.plot(*log["pos"].T, color=color, lw=2)
        ax.plot(*log["pos"][-1], "o", color=color, ms=5)
    ax.plot(*next(iter(logs.values()))["pos"][0], "o", color=INK2, ms=8)
    ax.plot(*T_GOAL, "*", color=INK, ms=13)
    ax.set_title(f"{title}\n相机在空间里的路线（米）", fontsize=11)
    ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_zlabel("z")
    ax.view_init(elev=22, azim=-60)
    # 某个方向几乎没动时（比如原地转），不让坐标轴自动放大到只剩数值误差
    allpos = np.vstack([log["pos"] for log in logs.values()] + [T_GOAL[None]])
    for setlim, lo, hi in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), allpos.min(0), allpos.max(0)):
        half = max((hi - lo) / 2 * 1.05, 0.05)
        setlim((lo + hi) / 2 - half, (lo + hi) / 2 + half)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(4))

    for ax, law in zip(axes[1:4], ("ibvs", "control", "target")):
        log = logs[law]
        name, color = LAWS[law]
        for i in range(4):
            ax.plot(log["xy"][:, i, 0], log["xy"][:, i, 1], color=color, lw=1.8)
        ax.plot(start_xy[:, 0], start_xy[:, 1], "o", color=INK2, ms=6)
        ax.plot(XY_GOAL[:, 0], XY_GOAL[:, 1], "*", color=INK, ms=11)
        ax.add_patch(plt.Rectangle((-FOV_X, -FOV_Y), 2 * FOV_X, 2 * FOV_Y, fill=False, ec=INK2, ls="--", lw=1))
        used, steps_out = fov_usage(log["xy"])
        note = f"有 {steps_out} 步出了画面" if steps_out else "始终在画面内"
        ax.set_title(f"{name}：4 个点的画面路线\n最靠边用掉视场 {used * 100:.0f}%，{note}", fontsize=11)
        ax.set_xlim(-1.05, 1.05), ax.set_ylim(0.8, -0.8)
        ax.set_aspect("equal")
        ax.grid(alpha=0.25)

    ax = axes[4]
    for law, log in logs.items():
        name, color = LAWS[law]
        ax.plot(np.arange(len(log["pos"])) * DT, log["pos"][:, 2], color=color, lw=2)
    ax.axhline(T_GOAL[2], color=INK2, ls="--", lw=1)
    ax.set_title("相机高度（米），虚线是目标高度", fontsize=11)
    ax.set_xlabel("时间（秒）")
    ax.grid(alpha=0.25)


def main():
    (_, _, R_gen, t_gen, _), _, (_, _, R_rotz, t_rotz, _) = stage2.CASES

    # 先确认：这里的 IBVS 和阶段 2 的脚本跑出来一模一样，PnP 在没有偏差时能还原真值位姿
    for R0, t0 in ((R_gen, t_gen), (R_rotz, t_rotz)):
        (ref, _), mine = stage2.run(R0, t0, "true"), run(R0, t0, "ibvs")   # 阶段 2 的 run() 现在多返回一个提前结束的原因
        assert np.array_equal(ref["pos"], mine["pos"]) and np.array_equal(ref["xy"], mine["xy"])
        R_est, t_est = estimate_pose(ibvs.project(to_cam(R0, t0, SQUARE)))
        assert np.allclose(R_est, R0.T, atol=1e-6) and np.allclose(t_est, -R0.T @ t0, atol=1e-6)
    print("自检通过：IBVS 与 sim/ibvs_points.py 逐步相同；无偏差时 PnP 还原真值位姿")
    print(f"视场范围：{IMG_W}×{IMG_H} 像素、焦距 {FOCAL_PX:.0f} 像素，归一化坐标 |x| <= {FOV_X:.2f}、|y| <= {FOV_Y:.2f}")

    R_fov, t_fov = find_fov_case()
    w_fov = pbvs.matrix_to_rotvec(R_GOAL.T @ R_fov)
    rows = []

    def case(title, R0, t0, specs, tail=False):
        print(f"\n{title}")
        logs = {}
        for law, kwargs, extra in specs:
            logs[law] = run(R0, t0, law, **kwargs)
            report(LAWS[law][0] + extra, logs[law], tail)
        rows.append((title, logs, ibvs.project(to_cam(R0, t0, SQUARE))))

    truth = [("ibvs", {}, "（真实深度）"), ("control", {}, ""), ("target", {}, "")]
    case("1. 一般情况（位姿用真值）", R_gen, t_gen, truth)
    case("2. 绕光轴转 150 度（位姿用真值）", R_rotz, t_rotz, truth)
    bias = dict(pose="pnp", focal_scale=FOCAL_SCALE_BIAS)
    case(f"3. 一般情况，焦距估大 {FOCAL_SCALE_BIAS * 100 - 100:.0f}%（位姿由 PnP 算）", R_gen, t_gen, [
        ("ibvs", dict(depth="goal", focal_scale=FOCAL_SCALE_BIAS), "（目标画面用示教，深度用 0.5 米）"),
        ("control", bias, "（目标位姿按米写死）"),
        ("target", bias, "（目标位姿按米写死）"),
        ("control_taught", bias, ""),
    ])
    noise = dict(pose="pnp", noise_px=NOISE_PX)
    case(f"4. 一般情况，画面坐标加 {NOISE_PX:.0f} 像素噪声（位姿由 PnP 算）", R_gen, t_gen, [
        ("ibvs", dict(depth="goal", noise_px=NOISE_PX), "（深度用 0.5 米）"),
        ("control", noise, ""),
        ("target", noise, ""),
    ], tail=True)
    seeds = range(1, 21)
    print(f"  换 {len(seeds)} 组不同的随机噪声重复，最后 {TAIL * DT:.0f} 秒真实位置偏差的均方根（毫米），均值 ± 标准差：")
    for law, kwargs in (("ibvs", dict(depth="goal", noise_px=NOISE_PX)), ("control", noise), ("target", noise)):
        rms = [np.sqrt((run(R_gen, t_gen, law, seed=sd, **kwargs)["pos_err"][-TAIL:] ** 2).mean()) * 1000
               for sd in seeds]
        print(f"      {LAWS[law][0]}: {np.mean(rms):.2f} ± {np.std(rms):.2f}")
    case(f"5. 专门搜出来的起点（位姿用真值）：位置 {np.round(t_fov, 3)} 米，"
         f"相对目标姿态的旋转向量 {np.round(np.degrees(w_fov), 1)} 度", R_fov, t_fov, truth)

    fig = plt.figure(figsize=(25, 4.6 * len(rows) + 0.8))
    for r, (title, logs, start_xy) in enumerate(rows):
        axes = [fig.add_subplot(len(rows), 5, r * 5 + 1, projection="3d")]
        axes += [fig.add_subplot(len(rows), 5, r * 5 + c) for c in range(2, 6)]
        draw_row(axes, title.split("：位置")[0], logs, start_xy)
    handles = [Line2D([], [], color=c, lw=2.5, label=n) for n, c in LAWS.values()]
    handles += [Line2D([], [], color=INK2, marker="o", ls="", ms=8, label="起点"),
                Line2D([], [], color=INK, marker="*", ls="", ms=13, label="目标"),
                Line2D([], [], color=INK2, ls="--", lw=1, label=f"视场边界 |x|≤{FOV_X:.2f}, |y|≤{FOV_Y:.2f}")]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / (4.6 * len(rows) + 0.8)))
    path = os.path.join(ROOT, "docs", "图", "阶段3_pbvs对比.png")
    fig.savefig(path, dpi=100)
    print("\n图片:", path)


if __name__ == "__main__":
    main()
