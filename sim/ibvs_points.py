"""阶段 2：IBVS 的纯数值仿真。

一个可以在空间里自由飞的相机，看着世界里固定的 4 个点（一个正方形的四个角）。
目标：让这 4 个点在画面里走到指定位置。没有机械臂，没有渲染，只有数学。

运行（在项目根目录）：
    ../g1_isaacsim/.venv-isaacsim6/bin/python sim/ibvs_points.py
图片存到 docs/图/。
"""
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "robot"))
from ibvs import project, control  # noqa: E402

for _name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "AR PL UMing CN"):
    if any(f.name == _name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [_name]
        break
plt.rcParams["axes.unicode_minus"] = False

DT = 0.02      # 每步 0.02 秒，相当于 50 帧/秒
STEPS = 600    # 一共 12 秒
GAIN = 0.5

# 世界里的 4 个点：边长 0.2 米的正方形，放在 z=0 的平面上
SQUARE = 0.1 * np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=float)


def rot(axis, deg):
    """绕某个轴转 deg 度的旋转矩阵。"""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def exp_rot(w):
    """旋转向量 -> 旋转矩阵。"""
    angle = np.linalg.norm(w)
    return np.eye(3) if angle < 1e-12 else rot(w / angle, np.degrees(angle))


def to_cam(R, t, pts_world):
    """世界坐标 -> 相机坐标。R、t 是相机在世界里的姿态和位置。"""
    return (pts_world - t) @ R


# 目标：相机在正方形正上方 0.5 米，正对着它（相机 Z 轴朝向 -世界Z）
R_GOAL = rot([1, 0, 0], 180)
T_GOAL = np.array([0.0, 0.0, 0.5])
XY_GOAL = project(to_cam(R_GOAL, T_GOAL, SQUARE))
Z_GOAL = 0.5


def run(R0, t0, depth="true"):
    """从初始姿态 (R0, t0) 跑一次。depth='true' 用真实深度，'goal' 一直用目标处的深度。"""
    R, t = R0.copy(), t0.copy()
    log = {"xy": [], "err": [], "vel": [], "pos": []}
    for _ in range(STEPS):
        P = to_cam(R, t, SQUARE)
        if np.any(P[:, 2] <= 0.01):
            break  # 点跑到相机后面了，画面里已经看不到
        xy = project(P)
        Z = P[:, 2] if depth == "true" else Z_GOAL
        v, e = control(xy, XY_GOAL, Z, GAIN)
        log["xy"].append(xy)
        log["err"].append(np.linalg.norm(e))
        log["vel"].append(v)
        log["pos"].append(t.copy())
        # 相机按自己坐标系里的速度走一小步
        t = t + R @ v[:3] * DT
        R = R @ exp_rot(v[3:] * DT)
    return {k: np.array(val) for k, val in log.items()}


CASES = [
    ("一般情况", "真实深度", rot([0, 0, 1], 40) @ rot([1, 0, 0], 200) @ rot([0, 1, 0], 15),
     np.array([0.15, -0.10, 0.80]), "true"),
    ("一般情况", "只用目标处的深度", rot([0, 0, 1], 40) @ rot([1, 0, 0], 200) @ rot([0, 1, 0], 15),
     np.array([0.15, -0.10, 0.80]), "goal"),
    ("绕光轴转 150 度", "真实深度", R_GOAL @ rot([0, 0, 1], 150),
     np.array([0.0, 0.0, 0.5]), "true"),
]


def main():
    out_dir = os.path.join(ROOT, "docs", "图")
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(len(CASES), 3, figsize=(15, 4.3 * len(CASES)))
    for row, (name, depth_name, R0, t0, depth) in enumerate(CASES):
        log = run(R0, t0, depth)
        time = np.arange(len(log["err"])) * DT
        title = f"{name}（{depth_name}）"

        ax = axes[row, 0]
        for i in range(4):
            ax.plot(log["xy"][:, i, 0], log["xy"][:, i, 1], lw=1.5)
            ax.plot(*log["xy"][0, i], "o", color="gray", ms=6)
        ax.plot(XY_GOAL[:, 0], XY_GOAL[:, 1], "r*", ms=13, label="目标位置")
        ax.plot([], [], "o", color="gray", label="起点")
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_title(f"{title}\n4 个点在画面里走的路线")
        ax.legend(loc="best")
        ax.grid(alpha=0.3)

        ax = axes[row, 1]
        ax.semilogy(time, log["err"])
        ax.set_title("画面误差（对数坐标）")
        ax.set_xlabel("时间（秒）")
        ax.grid(alpha=0.3, which="both")

        ax = axes[row, 2]
        ax.plot(time, log["pos"][:, 2], label="相机离正方形的高度")
        ax.axhline(T_GOAL[2], color="r", ls="--", lw=1, label="目标高度")
        ax.set_title("相机高度（米）")
        ax.set_xlabel("时间（秒）")
        ax.legend(loc="best")
        ax.grid(alpha=0.3)

        final_pos_err = np.linalg.norm(log["pos"][-1] - T_GOAL)
        print(f"{title}: 步数 {len(time)}, 画面误差 {log['err'][0]:.3f} -> {log['err'][-1]:.2e}, "
              f"最终位置偏差 {final_pos_err * 1000:.3f} 毫米, "
              f"高度范围 {log['pos'][:, 2].min():.3f} ~ {log['pos'][:, 2].max():.3f} 米")
    fig.tight_layout()
    path = os.path.join(out_dir, "阶段2_ibvs点特征.png")
    fig.savefig(path, dpi=110)
    print("图片:", path)


if __name__ == "__main__":
    main()
