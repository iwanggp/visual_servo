"""生成码的贴图和可以在 Isaac Sim 里打开的场景文件 usd/tube_insert_scene.usda。

运行（在项目根目录）：
    /home/wanggp/wanggp/project/g1_isaacsim/.venv-isaacsim6/bin/python sim/tube_insert/build_scene.py
场景是示教状态：架子在示教位置，机械臂在悬停姿态（试管对着目标孔，管尖在孔口上方 2 厘米）。
打开后按播放是真的物理仿真：关节是速度驱动、目标速度 0，所以机械臂停在原地不动。
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as c  # noqa: E402
import kin  # noqa: E402
import scene  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
TEXTURE = ROOT / "usd" / "textures" / "tag36h11_0.png"
SCENE = ROOT / "usd" / "tube_insert_scene.usda"


def make_tag_texture(path=TEXTURE, cell=50):
    """码 + 四周一格白边。图的上边就是码正着看的上边。"""
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, c.TAG_FAMILY))
    assert dictionary.markerSize + 2 == c.TAG_CELLS
    tag = cv2.aruco.generateImageMarker(dictionary, c.TAG_ID, c.TAG_CELLS * cell)
    q = c.TAG_QUIET_CELLS * cell
    canvas = np.full((tag.shape[0] + 2 * q,) * 2, 255, np.uint8)
    canvas[q:-q, q:-q] = tag
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)
    return path


def hover_q(hole_w=c.HOLE_W_NOMINAL, cam_height=c.CAM_ABOVE_TIP + c.HOVER_HEIGHT):
    q, ep, er = kin.ik(c.end_pose_over(hole_w, cam_height), kin.Q_SEED)
    assert ep < 1e-6 and er < 1e-6, (ep, er)
    return q


if __name__ == "__main__":
    make_tag_texture()
    q = hover_q()
    stage, _ = scene.build_scene(SCENE, c.rack_pose(), q, "./textures/" + TEXTURE.name)
    stage.GetRootLayer().Save()
    margin = np.degrees(np.min(np.minimum(q - c.Q_MIN, c.Q_MAX - q)))
    print(f"写出 {SCENE}")
    print(f"悬停姿态关节角（度）：{np.degrees(q).round(2).tolist()}，离限位最少 {margin:.1f} 度")
    print(f"目标孔（世界）：{c.HOLE_W_NOMINAL.tolist()}，码中心（世界）：{c.T_W_T_NOMINAL[:3, 3].round(4).tolist()}")
