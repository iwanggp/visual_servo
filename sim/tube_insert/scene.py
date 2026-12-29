"""搭插试管的场景，写成 USD。只用 pxr 和 numpy，不需要启动 Isaac Sim。

场景里有什么（单位米，Z 向上，世界原点 = 机械臂基座底面中心 = 桌面）
- /World/Table        桌面（静态碰撞体）
- /World/Rack         试管架，整体位姿 = 码在世界里的位姿 T_W_T；下面的零件都写在码坐标系里
      TopPlate、MidPlate   打了孔的板，碰撞形状就是三角网格本身（静态物体，不做凸包近似，孔是通的）
      Base、WallA、WallB   底板和两头的立板，方盒子
      Tag                  贴着 AprilTag 贴图的方片，只是画面，不参与碰撞
- /World/Arm          7 轴机械臂：base + link_1..7 + tool（末端 E）+ tube（试管）
      每节连杆是一个刚体，7 个转动关节是速度驱动（刚度 0、有阻尼、有力矩上限）
      连杆没有碰撞形状，也不受重力（相当于理想的重力补偿）；只有试管有碰撞形状（胶囊体）
      试管用固定关节接在 tool 上：是固定死的，不是靠手指摩擦夹住的
      /World/Arm/tool/cam_rig/servo_camera   手腕相机
- physics=False 时不写任何物理属性，连杆位姿可以按帧写成动画（给事后播放用）
"""
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

import config as c
import kin

LINKS = ["base"] + [f"link_{i + 1}" for i in range(c.N_JOINTS)] + ["tool", "tube"]
ARM = "/World/Arm"
RACK = "/World/Rack"
CAMERA = f"{ARM}/tool/cam_rig/servo_camera"
TUBE = f"{ARM}/tube"
OVERVIEW = "/World/OverviewCam"
CLOSEUP = "/World/CloseupCam"
T_G_TUBE = np.eye(4); T_G_TUBE[2, 3] = c.TUBE_TOP_IN_G + c.TUBE_LENGTH / 2      # 试管刚体的原点在试管正中间
T_E_TUBE = c.T_E_G @ T_G_TUBE


def gf(T):
    """4×4（列向量约定）-> Gf.Matrix4d（USD 是行向量约定，要转置）。"""
    return Gf.Matrix4d(*np.asarray(T, dtype=float).T.ravel().tolist())


def from_gf(m):
    return np.array(m, dtype=float).T


def link_world_poses(q):
    """各连杆（顺序同 LINKS）在世界里的位姿。"""
    poses = kin.link_poses(q)
    return [np.eye(4)] + poses + [poses[-1] @ T_E_TUBE]


def _color(geom, rgb, opacity=1.0):
    geom.CreateDisplayColorAttr([Gf.Vec3f(*rgb)])
    if opacity < 1:
        geom.CreateDisplayOpacityAttr([opacity])


def _box(stage, path, center, size, rgb, opacity=1.0):
    """方盒子，直接写成 8 个顶点的网格（不用“单位立方体 + 缩放”，那样在 RTX 渲染里侧面会发黑）。"""
    cx, cy, cz = [float(v) for v in center]
    hx, hy, hz = [float(v) / 2 for v in size]
    pts = [(cx + sx * hx, cy + sy * hy, cz + sz * hz) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr([0, 2, 3, 1, 4, 5, 7, 6, 0, 1, 5, 4, 2, 6, 7, 3, 0, 4, 6, 2, 1, 3, 7, 5])
    mesh.CreateSubdivisionSchemeAttr("none")
    _color(mesh, rgb, opacity)
    return mesh.GetPrim()


def _rod(stage, path, p0, p1, radius, rgb):
    """p0 到 p1 的一根圆柱。"""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    length = np.linalg.norm(p1 - p0)
    if length < 1e-6:
        return None
    z = (p1 - p0) / length
    x = np.cross([0, 1, 0], z) if abs(z[1]) < 0.9 else np.cross([1, 0, 0], z)
    x /= np.linalg.norm(x)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, (p0 + p1) / 2
    cyl = UsdGeom.Cylinder.Define(stage, path)
    cyl.CreateAxisAttr("Z"); cyl.CreateRadiusAttr(radius); cyl.CreateHeightAttr(float(length))
    cyl.AddTransformOp().Set(gf(T))
    _color(cyl, rgb)
    return cyl.GetPrim()


def _ball(stage, path, center, radius, rgb):
    s = UsdGeom.Sphere.Define(stage, path)
    s.CreateRadiusAttr(radius)
    s.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in center]))
    _color(s, rgb)
    return s.GetPrim()


def _collider(prim, mesh_exact=False):
    UsdPhysics.CollisionAPI.Apply(prim)
    if mesh_exact:
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")     # 用三角网格本身，孔不会被填上
    elif prim.IsA(UsdGeom.Mesh):
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")   # 方盒子：凸包就是它自己
    prim.AddAppliedSchema("PhysxCollisionAPI")
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.001)
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)


# ---------- 打孔的板 ----------
def plate_mesh(z_top, z_bot):
    """架子上一层打了孔的板（码坐标系）。返回顶点和三角形下标。面的朝向都朝外。"""
    pts, tris = [], []

    def add(p):
        pts.append(p); return len(pts) - 1

    def quad(a, b, cc, d):
        tris.extend([(a, b, cc), (a, cc, d)])

    half, n = c.HOLE_PITCH / 2, c.HOLE_SEGMENTS
    r_vertex = c.HOLE_RADIUS / np.cos(np.pi / n)      # 外切多边形：边的中点正好在孔半径上
    for row in range(c.HOLE_ROWS):
        for col in range(c.HOLE_COLS):
            cx, cy = c.hole_in_tag(row, col)[:2, 3]
            ring = []
            for k in range(n):
                a = 2 * np.pi * k / n
                d = np.array([np.cos(a), np.sin(a)])
                s = d * half / max(abs(d[0]), abs(d[1]))
                ring.append([add((cx + r_vertex * d[0], cy + r_vertex * d[1], z)) for z in (z_top, z_bot)]
                            + [add((cx + s[0], cy + s[1], z)) for z in (z_top, z_bot)])
            for k in range(n):
                (ct0, cb0, st0, sb0), (ct1, cb1, st1, sb1) = ring[k], ring[(k + 1) % n]
                quad(ct0, st0, st1, ct1)        # 顶面
                quad(cb0, cb1, sb1, sb0)        # 底面
                quad(ct0, ct1, cb1, cb0)        # 孔壁，朝孔轴
    x0, x1 = c.RACK_X; y0, y1 = c.RACK_Y
    gx0, gx1 = c.HOLE_X0 - half, c.HOLE_X0 + c.HOLE_PITCH * (c.HOLE_COLS - 1) + half
    gy = c.HOLE_PITCH * c.HOLE_ROWS / 2
    for ax0, ax1, ay0, ay1 in [(x0, gx0, y0, y1), (gx1, x1, y0, y1), (gx0, gx1, y0, -gy), (gx0, gx1, gy, y1)]:
        quad(*[add(p) for p in [(ax0, ay0, z_top), (ax1, ay0, z_top), (ax1, ay1, z_top), (ax0, ay1, z_top)]])
        quad(*[add(p) for p in [(ax0, ay0, z_bot), (ax0, ay1, z_bot), (ax1, ay1, z_bot), (ax1, ay0, z_bot)]])
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    for i in range(4):                          # 四周的侧面
        (ax, ay), (bx, by) = corners[i], corners[(i + 1) % 4]
        quad(add((ax, ay, z_bot)), add((bx, by, z_bot)), add((bx, by, z_top)), add((ax, ay, z_top)))
    return np.array(pts), np.array(tris)


def _mesh(stage, path, pts, tris, rgb):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*[float(v) for v in p]) for p in pts]))
    mesh.CreateFaceVertexCountsAttr([3] * len(tris))
    mesh.CreateFaceVertexIndicesAttr([int(i) for i in tris.ravel()])
    mesh.CreateSubdivisionSchemeAttr("none")
    _color(mesh, rgb)
    return mesh.GetPrim()


def build_rack(stage, T_W_T, tag_texture, physics=True, root=RACK):
    rack = UsdGeom.Xform.Define(stage, root)
    rack.AddTransformOp().Set(gf(T_W_T))
    grey = (0.62, 0.70, 0.80)
    H = c.RACK_HEIGHT
    parts = [_mesh(stage, f"{root}/TopPlate", *plate_mesh(0.0, -c.RACK_TOP_THICK), grey),
             _mesh(stage, f"{root}/MidPlate", *plate_mesh(c.RACK_MID_Z[1] - H, c.RACK_MID_Z[0] - H), grey)]
    x0, x1 = c.RACK_X; y0, y1 = c.RACK_Y
    wall_t, z_lo, z_hi = 0.003, c.RACK_BASE_THICK - H, -c.RACK_TOP_THICK
    boxes = [_box(stage, f"{root}/Base", ((x0 + x1) / 2, 0, c.RACK_BASE_THICK / 2 - H), (x1 - x0, y1 - y0, c.RACK_BASE_THICK), grey),
             _box(stage, f"{root}/WallA", (x0 + wall_t / 2, 0, (z_lo + z_hi) / 2), (wall_t, y1 - y0, z_hi - z_lo), grey),
             _box(stage, f"{root}/WallB", (x1 - wall_t / 2, 0, (z_lo + z_hi) / 2), (wall_t, y1 - y0, z_hi - z_lo), grey)]
    if physics:
        for prim in parts:
            _collider(prim, mesh_exact=True)
        for prim in boxes:
            _collider(prim)
    # 码：一张带白边的方片，贴图的上边对着 +Y_T
    h = c.TAG_PATCH / 2
    tag = UsdGeom.Mesh.Define(stage, f"{root}/Tag")
    tag.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(-h, -h, c.TAG_LIFT), Gf.Vec3f(h, -h, c.TAG_LIFT),
                                        Gf.Vec3f(h, h, c.TAG_LIFT), Gf.Vec3f(-h, h, c.TAG_LIFT)]))
    tag.CreateFaceVertexCountsAttr([4]); tag.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    tag.CreateSubdivisionSchemeAttr("none")
    UsdGeom.PrimvarsAPI(tag.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
        Vt.Vec2fArray([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)]))
    mat = UsdShade.Material.Define(stage, "/World/Looks/tag")
    shader = UsdShade.Shader.Define(stage, "/World/Looks/tag/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, "/World/Looks/tag/Reader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tex = UsdShade.Shader.Define(stage, "/World/Looks/tag/Texture")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tag_texture)
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(tag.GetPrim()).Bind(mat)
    return rack


def build_tube_geom(stage, path, physics):
    """一支试管的形状：胶囊体（圆柱 + 两头半球），总长 100 毫米。原点在正中间，轴线是 Z。"""
    cap = UsdGeom.Capsule.Define(stage, path)
    cap.CreateAxisAttr("Z"); cap.CreateRadiusAttr(c.TUBE_RADIUS); cap.CreateHeightAttr(c.TUBE_LENGTH - 2 * c.TUBE_RADIUS)
    _color(cap, (0.85, 0.25, 0.20))
    if physics:
        _collider(cap.GetPrim())
        mat = UsdShade.Material.Define(stage, "/World/Looks/tube_physics")
        pm = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        pm.CreateStaticFrictionAttr(0.3); pm.CreateDynamicFrictionAttr(0.3); pm.CreateRestitutionAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(cap.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
    return cap.GetPrim()


def _rigid(prim, mass, gravity=True):
    UsdPhysics.RigidBodyAPI.Apply(prim)
    m = UsdPhysics.MassAPI.Apply(prim)
    m.CreateMassAttr(mass)
    inertia = max(mass * 0.01, 1e-5)
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(inertia, inertia, inertia))
    m.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0))
    prim.AddAppliedSchema("PhysxRigidBodyAPI")
    prim.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool).Set(not gravity)
    prim.CreateAttribute("physxRigidBody:maxDepenetrationVelocity", Sdf.ValueTypeNames.Float).Set(0.5)
    prim.CreateAttribute("physxRigidBody:sleepThreshold", Sdf.ValueTypeNames.Float).Set(0.0)


def never_sleep(articulation_prim):
    """不让关节树“睡着”。被挡住不动的物体一旦睡着，物理引擎就不再报它的接触力（读出来是 0）。"""
    articulation_prim.AddAppliedSchema("PhysxArticulationAPI")
    articulation_prim.CreateAttribute("physxArticulation:sleepThreshold", Sdf.ValueTypeNames.Float).Set(0.0)
    articulation_prim.CreateAttribute("physxArticulation:stabilizationThreshold", Sdf.ValueTypeNames.Float).Set(0.0)


def build_arm(stage, q, physics=True):
    """返回 {连杆名: 变换属性}，physics=False 时可以往里写动画。"""
    arm = UsdGeom.Xform.Define(stage, ARM)
    body, joint_rgb, tool_rgb = (0.86, 0.87, 0.90), (0.20, 0.35, 0.65), (0.25, 0.26, 0.28)
    ops = {}
    for name, T in zip(LINKS, link_world_poses(q)):
        xf = UsdGeom.Xform.Define(stage, f"{ARM}/{name}")
        ops[name] = xf.AddTransformOp()
        ops[name].Set(gf(T))
    # 外形：每节连杆在自己的关节处一个球，再连一根圆柱到下一个关节
    _rod(stage, f"{ARM}/base/body", (0, 0, 0), kin.ORIGINS[0][:3, 3], 0.045, tool_rgb)
    for i in range(c.N_JOINTS):
        _ball(stage, f"{ARM}/link_{i + 1}/joint", (0, 0, 0), 0.036, joint_rgb)
        _rod(stage, f"{ARM}/link_{i + 1}/body", (0, 0, 0), kin.ORIGINS[i + 1][:3, 3], 0.028, body)
    # 末端上的东西（写在工具系 G 里）：法兰到夹爪的连接块、夹爪本体、两根手指、相机支架和相机外壳
    grip = UsdGeom.Xform.Define(stage, f"{ARM}/tool/grip")
    grip.AddTransformOp().Set(gf(c.T_E_G))
    g, r = f"{ARM}/tool/grip", c.TUBE_RADIUS
    _box(stage, f"{g}/adapter", (-0.020, 0, 0.0), (0.030, 0.050, 0.050), tool_rgb)
    _box(stage, f"{g}/gripper", (0, 0, 0.020), (0.050, 0.044, 0.060), tool_rgb)
    finger_len = c.TUBE_TOP_IN_G + c.GRIP_LENGTH - 0.050
    for side, y in (("l", r + 0.003), ("r", -r - 0.003)):
        _box(stage, f"{g}/finger_{side}", (0, y, 0.050 + finger_len / 2), (0.016, 0.006, finger_len), tool_rgb)
    cx = c.T_G_C[0, 3]
    _box(stage, f"{g}/cam_bracket", (cx / 2 + 0.012, 0, -0.016), (cx - 0.024, 0.020, 0.006), tool_rgb)
    _box(stage, f"{g}/cam_body", (cx, 0, -0.016), (0.030, 0.030, 0.028), (0.10, 0.10, 0.12))     # 外壳在光心后面，不挡画面
    rig = UsdGeom.Xform.Define(stage, f"{ARM}/tool/cam_rig")           # 本项目的相机系 C（X 右 Y 下 Z 前）
    rig.AddTransformOp().Set(gf(c.T_E_C))
    cam = UsdGeom.Camera.Define(stage, CAMERA)                          # USD 相机是 X 右 Y 上 -Z 前：绕 X 转 180 度
    cam.AddTransformOp().Set(gf(np.diag([1.0, -1.0, -1.0, 1.0])))
    cam.CreateHorizontalApertureAttr(6.4); cam.CreateVerticalApertureAttr(6.4 * c.IMG_H / c.IMG_W)
    cam.CreateFocalLengthAttr(6.4 * c.FOCAL_PX / c.IMG_W)               # 焦距（像素）= 宽度像素 × 焦距 ÷ 画幅宽
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10.0))
    tube_geom = build_tube_geom(stage, f"{TUBE}/body", physics)

    if physics:
        arm.GetPrim().AddAppliedSchema("PhysicsArticulationRootAPI")
        never_sleep(arm.GetPrim())
        arm.GetPrim().CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(False)
        arm.GetPrim().CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(32)
        arm.GetPrim().CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(4)
        for name in LINKS:
            mass = c.TUBE_MASS if name == "tube" else (0.5 if name == "tool" else c.LINK_MASS)
            _rigid(stage.GetPrimAtPath(f"{ARM}/{name}"), mass, gravity=False)
        tube_prim = stage.GetPrimAtPath(TUBE)
        tube_prim.AddAppliedSchema("PhysxContactReportAPI")           # 让试管上的接触力能读出来
        tube_prim.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
        UsdGeom.Scope.Define(stage, f"{ARM}/joints")
        fixed = UsdPhysics.FixedJoint.Define(stage, f"{ARM}/joints/base_fixed")
        fixed.CreateBody1Rel().SetTargets([f"{ARM}/base"])
        deg = np.pi / 180
        for i in range(c.N_JOINTS):
            j = UsdPhysics.RevoluteJoint.Define(stage, f"{ARM}/joints/{c.JOINT_NAMES[i]}")
            j.CreateBody0Rel().SetTargets([f"{ARM}/{LINKS[i]}"]); j.CreateBody1Rel().SetTargets([f"{ARM}/{LINKS[i + 1]}"])
            origin = gf(kin.ORIGINS[i])
            j.CreateAxisAttr("Z")
            j.CreateLocalPos0Attr(Gf.Vec3f(origin.ExtractTranslation())); j.CreateLocalRot0Attr(Gf.Quatf(origin.ExtractRotationQuat()))
            j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0)); j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
            j.CreateLowerLimitAttr(float(np.degrees(c.Q_MIN[i]))); j.CreateUpperLimitAttr(float(np.degrees(c.Q_MAX[i])))
            drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")   # USD 里转动关节的单位是度
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(0.0); drive.CreateDampingAttr(c.JOINT_DAMPING * deg)
            drive.CreateMaxForceAttr(c.JOINT_MAX_TORQUE); drive.CreateTargetVelocityAttr(0.0)
            j.GetPrim().AddAppliedSchema("PhysxJointAPI")
            j.GetPrim().CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float).Set(c.JOINT_VEL_LIMIT / deg)
            state = j.GetPrim()
            state.AddAppliedSchema("PhysicsJointStateAPI:angular")      # 初始关节角，打开文件直接播放时从这个姿态开始
            state.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float).Set(float(np.degrees(q[i])))
            state.CreateAttribute("state:angular:physics:velocity", Sdf.ValueTypeNames.Float).Set(0.0)
        for name, parent, child, T in [("tool_fixed", "link_7", "tool", kin.ORIGINS[c.N_JOINTS]), ("tube_fixed", "tool", "tube", T_E_TUBE)]:
            j = UsdPhysics.FixedJoint.Define(stage, f"{ARM}/joints/{name}")
            j.CreateBody0Rel().SetTargets([f"{ARM}/{parent}"]); j.CreateBody1Rel().SetTargets([f"{ARM}/{child}"])
            m = gf(T)
            j.CreateLocalPos0Attr(Gf.Vec3f(m.ExtractTranslation())); j.CreateLocalRot0Attr(Gf.Quatf(m.ExtractRotationQuat()))
            j.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0)); j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    return ops


def look_at(eye, target):
    """USD 相机（-Z 朝前、Y 朝上）从 eye 看向 target 时的位姿。"""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = (eye - target) / np.linalg.norm(eye - target); x = np.cross([0, 0, 1], z); x /= np.linalg.norm(x)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, np.cross(z, x), z, eye
    return T


def new_stage(path, physics=True, fps=None):
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    if fps:
        stage.SetTimeCodesPerSecond(fps); stage.SetFramesPerSecond(fps)
    if physics:
        scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1)); scene.CreateGravityMagnitudeAttr(9.81)
        scene.GetPrim().AddAppliedSchema("PhysxSceneAPI")
        scene.GetPrim().CreateAttribute("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt).Set(round(1 / c.PHYSICS_DT))
        scene.GetPrim().CreateAttribute("physxScene:enableCCD", Sdf.ValueTypeNames.Bool).Set(False)
        scene.GetPrim().CreateAttribute("physxScene:solverType", Sdf.ValueTypeNames.Token).Set("TGS")
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight"); dome.CreateIntensityAttr(250.0)
    key = UsdLux.DistantLight.Define(stage, "/World/KeyLight"); key.CreateIntensityAttr(500.0); key.CreateAngleAttr(3.0)
    key.AddRotateXYZOp().Set(Gf.Vec3f(35.0, 20.0, 0.0))
    table = _box(stage, "/World/Table", (0.30, 0.0, -0.02), (1.20, 1.00, 0.04), (0.42, 0.36, 0.30))
    if physics:
        _collider(table)
    for path, eye, target, focal in [(OVERVIEW, (0.95, -0.75, 0.55), (0.25, 0.0, 0.15), 24.0),       # 整体视角
                                     (CLOSEUP, (0.62, -0.26, 0.20), (0.42, 0.0, 0.085), 24.0)]:        # 架子近景
        cam = UsdGeom.Camera.Define(stage, path)
        cam.AddTransformOp().Set(gf(look_at(eye, target))); cam.CreateFocalLengthAttr(focal)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 50.0))       # 默认近裁剪面是 1 米，会把机械臂和架子切开
    return stage


def build_scene(path, T_W_T, q, tag_texture, physics=True, fps=None):
    stage = new_stage(path, physics, fps)
    build_rack(stage, T_W_T, tag_texture, physics)
    ops = build_arm(stage, q, physics)
    return stage, ops


def bake_playback(path, T_W_T, q_frames, tag_texture, fps=round(1 / c.CONTROL_DT)):
    """把一段记录下来的关节角写成带动画的 USD（没有物理属性，只是照着记录摆连杆）。一帧对应一个控制周期。"""
    stage, ops = build_scene(path, T_W_T, q_frames[0], tag_texture, physics=False, fps=fps)
    stage.SetStartTimeCode(0); stage.SetEndTimeCode(len(q_frames) - 1)
    for k, q in enumerate(q_frames):
        for name, T in zip(LINKS, link_world_poses(q)):
            ops[name].Set(gf(T), k)
    stage.GetRootLayer().Save()
    return stage
