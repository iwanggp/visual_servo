"""看一眼“架子掉头放”时手腕相机在起点看到什么：码是不是真的被试管挡住了。只存图，不做控制。

运行（在项目根目录，不显示界面）：
    /home/wanggp/wanggp/project/g1_isaacsim/.venv-isaacsim6/bin/python sim/tube_insert/view_turned.py
输出：output/tube_insert/closed_loop/turned_view/ 下每种情况一张手腕相机画面和一张近景，屏幕上打印有没有检测到码、
      以及码的四个角按真值投影到画面里的位置（在不在画面内）。
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as c  # noqa: E402
import kin  # noqa: E402
from isaac_env import start_app  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "tube_insert" / "closed_loop" / "turned_view"

if __name__ == "__main__":
    app = start_app(headless=True)
    import cv2
    import detect
    from isaac_env import Env
    OUT.mkdir(parents=True, exist_ok=True)
    env = Env(app, ROOT / "usd" / "tube_insert_scene.usda", overview_res=(1280, 720))
    safe_q = kin.ik(c.end_pose_over(c.HOLE_W_NOMINAL, 0.30), kin.Q_SEED)[0]
    for name, turned, hole in (("正常放_孔1-1", False, (1, 1)), ("掉头放_孔1-0", True, (1, 0))):
        yaw = np.pi if turned else 0.0
        T_W_T = c.rack_pose(0.0, 0.0, yaw)
        hole_w = (T_W_T @ c.hole_in_tag(*hole))[:3, 3]
        for height, tag in ((c.START_CAM_HEIGHT, "起点"), (c.CAM_ABOVE_TIP + c.HOVER_HEIGHT, "悬停")):
            q = kin.ik(c.end_pose_over(hole_w, height), kin.Q_SEED)[0]
            env.teleport(safe_q); env.step(1, render=False)
            env.set_rack(T_W_T)
            env.teleport(q); env.step(15)
            image = env.wrist_image()
            det = detect.detect_tag(image)
            T_C_T = np.linalg.inv(env.truth()["T_W_C"]) @ T_W_T
            half = c.TAG_SIZE / 2
            corners = [(T_C_T @ np.array([sx * half, sy * half, 0, 1.0]))[:3] for sx, sy in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
            text = "，".join(f"({c.FOCAL_PX * p[0] / p[2] + c.CX:.0f}, {c.FOCAL_PX * p[1] / p[2] + c.CY:.0f})" for p in corners)
            print(f"[turned] {name} {tag}（相机高 {height:.2f} 米）：检测到码 = {det.found}；码四角按真值投影到画面（640×480）：{text}", flush=True)
            cv2.imwrite(str(OUT / f"{name}_{tag}_手腕.png"), image)
            cv2.imwrite(str(OUT / f"{name}_{tag}_近景.jpg"), env.closeup_image())
    app.close()
