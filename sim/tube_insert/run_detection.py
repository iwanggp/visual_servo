"""对数据集里的每张图做检测，结果写到 detections.json。不需要 Isaac Sim。

运行（在项目根目录）：
    /home/wanggp/wanggp/project/g1_isaacsim/.venv-isaacsim6/bin/python sim/tube_insert/run_detection.py

只读 images/ 和 obs.json（图像 + 实际关节角），**不读 truth.json**。每张图给两种结果：
    free    自由解：6 个自由度全由这一帧图像定
    plane   平面解：码面朝向取“架子平放在桌面上”（由关节角算出相机朝向），图像只定位置和绕竖直轴的转角
另外再对同一批图加上高斯噪声（标准差 NOISE_SIGMA 个灰度级，固定种子）做一遍，名字后面带 _noisy。
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detect  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "output" / "tube_insert" / "dataset"
NOISE_SIGMA = 3.0
NOISE_SEED = 7


def pack(d):
    if not d.found:
        return {"found": False}
    return {"found": True, "T_C_T": d.T.tolist(), "corners": d.corners.tolist(), "reproj_px": d.reproj_px, "ambiguity": d.ambiguity}


if __name__ == "__main__":
    obs = json.loads((DATA / "obs.json").read_text())
    rng = np.random.default_rng(NOISE_SEED)
    out = {}
    for name, o in obs.items():
        image = cv2.imread(str(DATA / "images" / f"{name}.png"))
        noisy = np.clip(image.astype(np.float32) + rng.normal(0.0, NOISE_SIGMA, image.shape), 0, 255).astype(np.uint8)
        normal = detect.plane_normal_in_cam(np.array(o["q"]))
        out[name] = {"free": pack(detect.detect_tag(image)), "plane": pack(detect.detect_tag(image, tag_normal_in_cam=normal)),
                     "free_noisy": pack(detect.detect_tag(noisy)), "plane_noisy": pack(detect.detect_tag(noisy, tag_normal_in_cam=normal))}
    (DATA / "detections.json").write_text(json.dumps(out))
    found = sum(v["free"]["found"] for v in out.values())
    print(f"[detect] {len(out)} 张图，看到码 {found} 张，没看到 {len(out) - found} 张；写到 {DATA / 'detections.json'}")
