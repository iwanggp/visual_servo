#!/usr/bin/env python3
"""开窗口：在 Isaac Sim 里打开 usd/ 下带动画的场景，自动循环播放。关窗口即退出。

窗口里左边是从旁边看全景的视图，右边是运动相机自己看到的画面（并排场景里有两台相机，就开两个）。
这是“事后播放算好的轨迹”（由 sim/bake_usd.py 从数值仿真导出），不是用渲染图像做闭环。

运行（在项目根目录）：
    export OMNI_KIT_ACCEPT_EULA=YES
    PY=/home/wanggp/wanggp/project/g1_isaacsim/.venv-isaacsim6/bin/python
    $PY sim/isaac_play.py usd/rot150_compare.usda          # 左 IBVS、右 PBVS control 并排
    $PY sim/isaac_play.py usd/rot150_ibvs.usda             # 只看 IBVS
    $PY sim/isaac_play.py usd/rot150_pbvs_control.usda     # 只看 PBVS control

可选参数
    --paused            打开后停在第 0 帧，不自动播放
    --shot 目录          验证用：依次把时间轴拨到几个时刻，把每个画面各存一张图到这个目录，然后自己退出
    --seconds N         验证用：正常播放 N 秒后自己退出
    --headless          验证用：不在屏幕上开窗口（和 --shot 一起用）。自动验证一律带这个参数，免得打扰正在用屏幕的人
"""
import sys
import time
from pathlib import Path

from isaacsim import SimulationApp

HEADLESS = "--headless" in sys.argv
app = SimulationApp({"headless": HEADLESS, "width": 1700, "height": 900})
import carb  # noqa: E402
import omni.timeline  # noqa: E402
import omni.ui as ui  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
from omni.kit.viewport.utility import (capture_viewport_to_file, create_viewport_window,  # noqa: E402
                                       get_viewport_from_window_name)
from pxr import UsdGeom  # noqa: E402

args = sys.argv[1:]
path = Path(next(a for a in args if a.endswith((".usda", ".usd", ".usdc")))).resolve()
shot_dir = Path(args[args.index("--shot") + 1]).resolve() if "--shot" in args else None
run_seconds = float(args[args.index("--seconds") + 1]) if "--seconds" in args else None


def pump(n):
    for _ in range(n):
        app.update()


carb.settings.get_settings().set("/app/viewport/grid/enabled", False)   # 不画视口自带的网格线，免得它出现在相机画面里
omni.usd.get_context().open_stage(str(path))
pump(20)
stage = omni.usd.get_context().get_stage()
fps = stage.GetTimeCodesPerSecond()

# 找到所有运动相机，并量出它们走过的范围，好把全景视角摆到都看得见的地方
cams, lo, hi = [], None, None
for prim in stage.Traverse():
    if prim.IsA(UsdGeom.Camera) and prim.GetName() == "servo_camera":
        cams.append(prim)
        for frame in range(int(stage.GetStartTimeCode()), int(stage.GetEndTimeCode()) + 1, 5):
            p = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(frame).ExtractTranslation()
            lo = [min(a, b) for a, b in zip(lo, p)] if lo else list(p)
            hi = [max(a, b) for a, b in zip(hi, p)] if hi else list(p)
assert cams, f"{path} 里没有找到名叫 servo_camera 的相机"
cx, top = (lo[0] + hi[0]) / 2, max(hi[2], 0.8)
dist = 1.2 * top + 0.6 * (hi[0] - lo[0]) + 0.8
get_viewport_from_window_name("Viewport").resolution = (900, 800)   # 全景画面接近方形，停靠后不留黑边
set_camera_view(eye=[cx + 0.55 * dist, -dist, 0.5 * top + 0.6], target=[cx, 0.0, 0.5 * top])
print(f"[play] 相机走过的范围 {[round(v, 3) for v in lo]} ~ {[round(v, 3) for v in hi]}，全景视角距离 {dist:.2f} 米", flush=True)

titles = []
main = None
for prim in cams:
    title = f"Camera {prim.GetParent().GetParent().GetName()}"   # 窗口标题用英文：Isaac 的界面字体显示不了中文
    win = create_viewport_window(title, width=660, height=540, position_x=40, position_y=80,
                                 camera_path=str(prim.GetPath()))
    win.viewport_api.resolution = (1280, 960)   # 和仿真里 640×480 的相机同样的长宽比；再小渲染器会报分辨率过低
    pump(20)
    main = ui.Workspace.get_window("Viewport")
    if main is not None:   # 停靠在全景画面右边；第二台相机的画面叠在第一台下面
        if titles:
            win.dock_in(ui.Workspace.get_window(titles[0]), ui.DockPosition.BOTTOM, 0.5)
        else:
            win.dock_in(main, ui.DockPosition.RIGHT, 0.36)
    titles.append(title)
    print(f"[play] 相机画面窗口已打开：{prim.GetPath()}", flush=True)
pump(20)

timeline = omni.timeline.get_timeline_interface()
timeline.set_looping(True)

if shot_dir is not None:
    shot_dir.mkdir(parents=True, exist_ok=True)
    pump(200)   # 等渲染器把场景和材质加载完
    for frame in (0, 70, 200, 599):
        timeline.set_current_time(frame / fps)
        pump(60)
        for name, tag in [("Viewport", "全景")] + [(t, t.split()[-1]) for t in titles]:
            out = shot_dir / f"{path.stem}_第{frame:03d}帧_{tag}.png"
            capture_viewport_to_file(get_viewport_from_window_name(name), str(out))
            pump(10)
            print(f"[play] 存图 {out}", flush=True)
    timeline.play()
    pump(120)
    try:   # 再存一张整个窗口的图，核对全景和相机画面确实并排停靠着
        from isaacsim.core.utils.extensions import enable_extension
        enable_extension("omni.kit.renderer.capture")
        pump(5)
        import omni.kit.renderer_capture
        whole = shot_dir / f"{path.stem}_整个窗口.png"
        omni.kit.renderer_capture.acquire_renderer_capture_interface().capture_next_frame_swapchain(str(whole))
        pump(30)
        print(f"[play] 存图 {whole}", flush=True)
    except Exception as exc:
        print(f"[play] 整个窗口的图没存成：{exc}", flush=True)
    print(f"[play] 播放中：{timeline.is_playing()}，当前 {timeline.get_current_time():.2f} 秒", flush=True)
    app.close()
    sys.exit(0)

if "--paused" not in args:
    timeline.play()
print(f"[play] 已打开 {path}，{'暂停' if '--paused' in args else '循环播放'}；关窗口即退出", flush=True)
ticks, t_start = 0, time.time()
while app.is_running():
    app.update()
    ticks += 1
    # 时间轴每刷新一次走 1/60 秒，不看实际过了多久；这台机器一秒能刷新一百多次，不限速会播成两倍速
    time.sleep(max(0.0, t_start + ticks / 60.0 - time.time()))
    if run_seconds is not None and ticks in (300, 480):   # 验证用：隔 3 秒各存一次三个画面，比较有没有在动
        check_dir = path.parent.parent / "output" / "阶段3_isaac"
        check_dir.mkdir(parents=True, exist_ok=True)
        for name in ["Viewport"] + titles:
            capture_viewport_to_file(get_viewport_from_window_name(name),
                                     str(check_dir / f"play_check_{ticks}_{name.replace(' ', '_')}.png"))
    if ticks % 300 == 0 and ticks <= 3000:   # 打开后报几次时间轴状态，确认确实在走
        print(f"[play] 已运行 {time.time() - t_start:.0f} 秒，播放中：{timeline.is_playing()}，"
              f"时间轴 {timeline.get_current_time():.2f} 秒", flush=True)
    if run_seconds is not None and time.time() - t_start >= run_seconds:
        print(f"[play] 已运行 {time.time() - t_start:.0f} 秒，按 --seconds 自己退出", flush=True)
        break
app.close()
