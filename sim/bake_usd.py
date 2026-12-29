"""把数值仿真算好的相机轨迹写成带动画的 USD，放到 usd/ 下，可以在 Isaac Sim 里打开播放。

这是“事后播放算好的轨迹”：轨迹来自 sim/pbvs_points.py 的纯数值仿真（和小结里的数字是同一次计算），
USD 里的相机只是照着走，没有用渲染出来的图像做闭环。

场景（单位米，Z 向上，坐标就是数值仿真的世界坐标）
- 一块平板，上面 4 个彩色圆片 = 仿真里正方形的四个角（红、绿、蓝、黄 对应第 0、1、2、3 个点）
- 运动的相机：每一步的位姿写成一个时间采样，50 帧/秒，和仿真一步对一帧
  相机旁有一个小盒子（机身）、三根坐标轴（红 X 右、绿 Y 下、蓝 Z 沿光轴向前）和视场线框
- 半透明的绿色机身 + 线框 = 目标位姿
- 一条线 = 相机走过的路线

坐标约定的换算
  本项目的相机坐标系是 X 右、Y 下、Z 向前；USD 的相机是 X 右、Y 上、-Z 向前。
  做法：每台相机一个 Xform（rig），它的位姿就是本项目约定下的 (R, t)；
  真正的 UsdGeom.Camera 放在它下面，固定绕 X 轴转 180 度（Y、Z 同时反号）。

运行（在项目根目录）：
    /home/wanggp/wanggp/project/g1_isaacsim/.venv-isaacsim6/bin/python sim/bake_usd.py
写完后会用 pxr 重新打开每个文件，核对帧范围、相机位置、朝向和 4 个点在相机里的投影。
"""
import os

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, Vt

import ibvs_points as stage2
import pbvs_points as stage3
from ibvs_points import DT, STEPS, SQUARE, R_GOAL, T_GOAL, ROOT

FPS = round(1 / DT)
OUT_DIR = os.path.join(ROOT, "usd")
NEAR_CLIP = 0.12      # 相机近裁剪面：比自己身上的坐标轴和线框（最远 0.10 米）远，免得它们挡住自己的画面
HORIZ_APERTURE = 20.955
LAW_COLOR = {"ibvs": (0.145, 0.490, 0.878), "control": (0.957, 0.447, 0.188)}   # 和对比图里的颜色一致
LAW_NAME = {"ibvs": "IBVS", "control": "PBVS_control"}
MARKER_COLORS = [(0.9, 0.1, 0.1), (0.1, 0.7, 0.2), (0.1, 0.3, 0.95), (0.95, 0.8, 0.1)]
FLIP_X180 = np.diag([1.0, -1.0, -1.0])   # 本项目相机系 <-> USD 相机系


def gf_matrix(R, t):
    """(R, t)（列向量约定：p_world = R·p + t） -> USD 的 4×4 矩阵（行向量约定，所以左上角是 Rᵀ）。"""
    M = np.eye(4)
    M[:3, :3] = np.asarray(R).T
    M[3, :3] = t
    return Gf.Matrix4d(*M.ravel().tolist())


def colored(geom, color, opacity=1.0):
    geom.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if opacity < 1:
        geom.CreateDisplayOpacityAttr([opacity])
    return geom


def box(stage, path, center, size, color, opacity=1.0):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    return colored(cube, color, opacity)


def lines(stage, path, segments, color, width=0.003):
    """若干条折线，画成细方棍拼起来的一个网格。segments: 每条是 N×3 的点。

    没用 UsdGeom.BasisCurves：Isaac Sim 6 打开带曲线的场景时渲染器会报
    “Unsupported type encountered during VtValue extraction”一类的警告，换成网格就没有。
    """
    points, counts, indices = [], [], []
    faces = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
    for seg in segments:
        seg = np.asarray(seg, dtype=float)
        a = seg[0]
        for b in seg[1:]:
            d = b - a
            length = np.linalg.norm(d)
            if length < 0.002 and b is not seg[-1]:
                continue   # 走得太近的点并掉，免得收敛以后堆出几百个看不见的小段
            if length < 1e-9:
                continue
            d = d / length
            u = np.cross(d, [0, 0, 1] if abs(d[2]) < 0.9 else [1, 0, 0])
            u = u / np.linalg.norm(u) * width / 2
            v = np.cross(d, u)
            base = len(points)
            points += [end + su * u + sv * v for end in (a, b) for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            counts += [4] * 6
            indices += [base + k for face in faces for k in face]
            a = b
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, q)) for q in points]))
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    return colored(mesh, color)


def camera_gizmo(stage, path, color, opacity=1.0, axes=True):
    """相机的样子，画在本项目的相机坐标系里（Z 向前）：机身在原点后面，线框表示视场。"""
    box(stage, f"{path}/body", (0, 0, -0.03), (0.07, 0.05, 0.06), color, opacity)
    d = 0.10
    c = np.array([[sx * stage3.FOV_X * d, sy * stage3.FOV_Y * d, d] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    frustum = [np.array([[0, 0, 0], p]) for p in c] + [np.vstack([c, c[:1]])]
    lines(stage, f"{path}/frustum", frustum, color, 0.002)
    if axes:
        for name, axis, col in (("x", 0, (1, 0, 0)), ("y", 1, (0, 0.8, 0)), ("z", 2, (0, 0.2, 1))):
            center, size = np.zeros(3), np.full(3, 0.006)
            center[axis], size[axis] = 0.05, 0.10
            box(stage, f"{path}/axis_{name}", center, size, col)


def bake(filename, title, tracks):
    """tracks: [(控制律, 仿真记录, 整套场景在世界里的平移)]。一条轨迹一套平板 + 相机。"""
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, filename)
    stage = Usd.Stage.CreateNew(path) if not os.path.exists(path) else Usd.Stage.Open(path)
    stage.GetRootLayer().Clear()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    n = len(tracks[0][1]["pos"])
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(n - 1)
    stage.SetTimeCodesPerSecond(FPS)
    stage.SetFramesPerSecond(FPS)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    # 写进文件里的文字只用英文：Isaac 的界面字体显示不了中文
    world.GetPrim().SetCustomDataByKey("note", f"{title}. Replay of a precomputed trajectory from sim/pbvs_points.py; "
                                               "rendered images are NOT fed back into the controller.")
    UsdLux.DomeLight.Define(stage, "/World/dome_light").CreateIntensityAttr(350.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/sun")
    sun.CreateIntensityAttr(400.0)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(35, 20, 0))
    box(stage, "/World/floor", (np.mean([o[0] for _, _, o in tracks]), 0, -0.02),
        (2.5 + max(o[0] for _, _, o in tracks), 2.5, 0.01), (0.32, 0.33, 0.36))

    for law, log, offset in tracks:
        root = f"/World/{LAW_NAME[law]}"
        UsdGeom.Xform.Define(stage, root).AddTranslateOp().Set(Gf.Vec3d(*offset))
        box(stage, f"{root}/board", (0, 0, -0.005), (0.4, 0.4, 0.01), (0.92, 0.92, 0.9))
        for i, (p, col) in enumerate(zip(SQUARE, MARKER_COLORS)):
            disc = UsdGeom.Cylinder.Define(stage, f"{root}/marker_{i}")
            disc.CreateRadiusAttr(0.015)
            disc.CreateHeightAttr(0.004)
            disc.CreateAxisAttr("Z")
            disc.AddTranslateOp().Set(Gf.Vec3d(*p))
            colored(disc, col)
        goal = UsdGeom.Xform.Define(stage, f"{root}/goal_pose")
        goal.AddTransformOp().Set(gf_matrix(R_GOAL, T_GOAL))
        camera_gizmo(stage, f"{root}/goal_pose", (0.1, 0.8, 0.3), opacity=0.3, axes=False)
        lines(stage, f"{root}/path", [log["pos"]], LAW_COLOR[law], 0.004)

        rig = UsdGeom.Xform.Define(stage, f"{root}/camera_rig")
        op = rig.AddTransformOp()
        for k in range(n):
            op.Set(gf_matrix(log["rot"][k], log["pos"][k]), Usd.TimeCode(k))
        camera_gizmo(stage, f"{root}/camera_rig", LAW_COLOR[law])
        cam = UsdGeom.Camera.Define(stage, f"{root}/camera_rig/servo_camera")
        cam.AddRotateXOp().Set(180.0)
        cam.CreateHorizontalApertureAttr(HORIZ_APERTURE)
        cam.CreateVerticalApertureAttr(HORIZ_APERTURE * stage3.IMG_H / stage3.IMG_W)
        cam.CreateFocalLengthAttr(HORIZ_APERTURE * stage3.FOCAL_PX / stage3.IMG_W)
        cam.CreateClippingRangeAttr(Gf.Vec2f(NEAR_CLIP, 100.0))
    stage.GetRootLayer().Save()
    return path


def check(path, tracks):
    """用 pxr 重新打开，核对帧范围、相机位置、光轴方向、4 个点在 USD 相机里的投影。"""
    stage = Usd.Stage.Open(path)
    n = len(tracks[0][1]["pos"])
    assert (stage.GetStartTimeCode(), stage.GetEndTimeCode(), stage.GetTimeCodesPerSecond()) == (0, n - 1, FPS)
    print(f"{os.path.relpath(path, ROOT)}: 帧 {stage.GetStartTimeCode():.0f} ~ {stage.GetEndTimeCode():.0f}，"
          f"{stage.GetTimeCodesPerSecond():.0f} 帧/秒，时长 {n / FPS:.0f} 秒")
    for law, log, offset in tracks:
        root = f"/World/{LAW_NAME[law]}"
        cam_prim = stage.GetPrimAtPath(f"{root}/camera_rig/servo_camera")
        cam = UsdGeom.Camera(cam_prim)
        markers = [np.array(UsdGeom.Xformable(stage.GetPrimAtPath(f"{root}/marker_{i}"))
                            .ComputeLocalToWorldTransform(0).ExtractTranslation()) for i in range(4)]
        worst_pos = worst_axis = worst_xy = 0.0
        heights = []
        for k in range(n):
            M = np.array(UsdGeom.Xformable(cam_prim).ComputeLocalToWorldTransform(k))
            pos, R_usd = M[3, :3], M[:3, :3].T            # 行向量约定 -> 列是相机各轴在世界里的方向
            heights.append(pos[2])
            worst_pos = max(worst_pos, np.abs(pos - offset - log["pos"][k]).max())
            worst_axis = max(worst_axis, np.abs(-R_usd[:, 2] - log["rot"][k][:, 2]).max())   # USD 相机朝 -Z 看
            # 把 4 个标记点投到 USD 相机里：x 向右，y 向上（所以取负号才是本项目的“向下为正”）
            P = (np.array(markers) - pos) @ R_usd
            xy = np.stack([P[:, 0] / -P[:, 2], -P[:, 1] / -P[:, 2]], axis=1)
            worst_xy = max(worst_xy, np.abs(xy - log["xy"][k]).max())
        assert worst_pos < 1e-9 and worst_axis < 1e-9 and worst_xy < 1e-9
        k_top = int(np.argmax(heights))
        gf = cam.GetCamera(0)
        print(f"    {LAW_NAME[law]}: 相机高度 第 0 帧 {heights[0]:.3f} 米，最高 {heights[k_top]:.3f} 米（第 {k_top} 帧，"
              f"{k_top / FPS:.2f} 秒），最后一帧 {heights[-1]:.4f} 米；仿真记录里最高 {log['pos'][:, 2].max():.3f} 米\n"
              f"        全部 {n} 帧与仿真记录的最大差：位置 {worst_pos:.1e} 米，光轴方向 {worst_axis:.1e}，"
              f"4 个点的画面坐标 {worst_xy:.1e}\n"
              f"        水平视场 {gf.GetFieldOfView(Gf.Camera.FOVHorizontal):.1f} 度，竖直 "
              f"{gf.GetFieldOfView(Gf.Camera.FOVVertical):.1f} 度")


def main():
    (_, _, R_gen, t_gen, _), _, (_, _, R_rotz, t_rotz, _) = stage2.CASES
    side = np.array([0.8, 0.0, 0.0])   # 并排时第二套场景往 +X 挪 0.8 米
    zero = np.zeros(3)
    for tag, title, R0, t0 in (("rot150", "150 deg rotation about the optical axis", R_rotz, t_rotz), ("general", "general case", R_gen, t_gen)):
        logs = {law: stage3.run(R0, t0, law) for law in ("ibvs", "control")}
        assert all(len(log["pos"]) == STEPS for log in logs.values())
        jobs = [(f"{tag}_ibvs.usda", f"{title}, IBVS (true depth)", [("ibvs", logs["ibvs"], zero)]),
                (f"{tag}_pbvs_control.usda", f"{title}, PBVS control (true pose)", [("control", logs["control"], zero)]),
                (f"{tag}_compare.usda", f"{title}, IBVS (left) and PBVS control (right) side by side",
                 [("ibvs", logs["ibvs"], zero), ("control", logs["control"], side)])]
        for filename, full_title, tracks in jobs:
            check(bake(filename, full_title, tracks), tracks)


if __name__ == "__main__":
    main()
