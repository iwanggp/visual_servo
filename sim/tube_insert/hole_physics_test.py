"""物理小测试：孔的碰撞形状是不是真的通的。**这不是闭环控制的结果，也没有机械臂。**

做法：并排摆 9 个同样的试管架，每个上方一支试管，试管只能沿竖直方向滑动（竖直滑轨，侧向完全不能动，
相当于被一只很硬的手竖直拿着），用速度驱动以 10 毫米/秒往下压（被挡住以后实测的下压力约 2.1 ~ 2.8 牛）。每支试管相对孔心横向偏开不同的距离。
试管 13 毫米、孔 15 毫米，单边间隙 1 毫米，所以：
    偏开 ≤ 1 毫米：应该一直下到底板（管尖进孔 65 毫米）
    偏开 > 1 毫米：圆底先滑进去一点，然后被孔沿卡住；卡住的深度可以用几何算出来，和仿真对比
    偏开 10 毫米：正好在两个孔中间，落在板面上，深度 0

运行（在项目根目录，无界面）：
    export OMNI_KIT_ACCEPT_EULA=YES
    /home/wanggp/wanggp/project/g1_isaacsim/.venv-isaacsim6/bin/python sim/tube_insert/hole_physics_test.py
输出：output/tube_insert/hole_test/（result.json、孔碰撞测试.png、overview.png、scene.usda）
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from isaac_env import ROOT, start_app  # noqa: E402

app = start_app(headless="--gui" not in sys.argv)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import RigidPrim  # noqa: E402
from pxr import Gf, Sdf, UsdGeom, UsdPhysics  # noqa: E402

import config as c  # noqa: E402
import scene  # noqa: E402

OUT = ROOT / "output" / "tube_insert" / "hole_test"
OFFSETS_MM = [0.0, 0.5, 0.9, 1.1, 1.5, 2.0, 3.0, 5.0, 10.0]
SPEED, PUSH_MAX, START_ABOVE, SECONDS = 0.010, 20.0, 0.020, 12.0
SPACING = 0.12


def predicted_depth(d_mm):
    """几何预测：管尖最多能进孔多深（毫米）。"""
    r, R = c.TUBE_RADIUS * 1000, c.HOLE_RADIUS * 1000
    if d_mm <= R - r:
        return c.SEAT_DEPTH * 1000
    gap = R - d_mm                      # 管轴到最近孔沿的水平距离；负数表示管轴已经在板子上方
    if gap <= 0:
        return 0.0
    return r - np.sqrt(max(r * r - gap * gap, 0.0))


OUT.mkdir(parents=True, exist_ok=True)
usd_path = OUT / "scene.usda"
stage = scene.new_stage(usd_path, physics=True)
for i, d in enumerate(OFFSETS_MM):
    T_W_T = c.rack_pose(0.0, (i - (len(OFFSETS_MM) - 1) / 2) * SPACING, 0.0)
    scene.build_rack(stage, T_W_T, str(ROOT / "usd" / "textures" / "tag36h11_0.png"), physics=True, root=f"/World/Rack_{i}")
    hole = (T_W_T @ c.hole_in_tag())[:3, 3]
    start = np.eye(4); start[:3, 3] = hole + [0.0, d / 1000, START_ABOVE + c.TUBE_LENGTH / 2]    # 试管刚体原点在试管正中间，这里试管是 Z 朝上放的
    case = UsdGeom.Xform.Define(stage, f"/World/Case_{i}")
    case.GetPrim().AddAppliedSchema("PhysicsArticulationRootAPI")
    scene.never_sleep(case.GetPrim())
    for name in ("mount", "tube"):
        xf = UsdGeom.Xform.Define(stage, f"/World/Case_{i}/{name}")
        xf.AddTransformOp().Set(scene.gf(start))
        scene._rigid(xf.GetPrim(), 0.05, gravity=False)
    scene.build_tube_geom(stage, f"/World/Case_{i}/tube/body", physics=True)
    tube = stage.GetPrimAtPath(f"/World/Case_{i}/tube")
    tube.AddAppliedSchema("PhysxContactReportAPI")
    tube.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
    fixed = UsdPhysics.FixedJoint.Define(stage, f"/World/Case_{i}/fix")
    fixed.CreateBody1Rel().SetTargets([f"/World/Case_{i}/mount"])
    fixed.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in start[:3, 3]])); fixed.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
    fixed.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0)); fixed.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    slide = UsdPhysics.PrismaticJoint.Define(stage, f"/World/Case_{i}/slide")
    slide.CreateBody0Rel().SetTargets([f"/World/Case_{i}/mount"]); slide.CreateBody1Rel().SetTargets([f"/World/Case_{i}/tube"])
    slide.CreateAxisAttr("Z")
    for attr in (slide.CreateLocalPos0Attr, slide.CreateLocalPos1Attr):
        attr(Gf.Vec3f(0, 0, 0))
    for attr in (slide.CreateLocalRot0Attr, slide.CreateLocalRot1Attr):
        attr(Gf.Quatf(1, 0, 0, 0))
    drive = UsdPhysics.DriveAPI.Apply(slide.GetPrim(), "linear")
    drive.CreateTypeAttr("force"); drive.CreateStiffnessAttr(0.0); drive.CreateDampingAttr(PUSH_MAX / SPEED)
    drive.CreateMaxForceAttr(PUSH_MAX); drive.CreateTargetVelocityAttr(-SPEED)
UsdGeom.Xformable(stage.GetPrimAtPath(scene.OVERVIEW)).GetOrderedXformOps()[0].Set(scene.gf(scene.look_at((1.55, -0.60, 0.62), (0.42, -0.03, 0.03))))
stage.GetRootLayer().Save()
del stage

omni.usd.get_context().open_stage(str(usd_path))
for _ in range(10):
    app.update()
world = World(stage_units_in_meters=1.0, physics_dt=c.PHYSICS_DT, rendering_dt=c.CONTROL_DT)
world.reset()
tubes = RigidPrim(prim_paths_expr="/World/Case_.*/tube", name="tubes", track_contact_forces=True, max_contact_count=64)
tubes.initialize()
over = rep.AnnotatorRegistry.get_annotator("rgb")
over.attach(rep.create.render_product(scene.OVERVIEW, (1280, 720)))
order = [int(p.split("_")[-1].split("/")[0]) for p in tubes.prim_paths]
depth_log, force_log = [], []
for k in range(round(SECONDS / c.CONTROL_DT)):
    world.step(render=True)
    pos, _ = tubes.get_world_poses()
    tip_z = np.asarray(pos, float)[:, 2] - c.TUBE_LENGTH / 2
    depth = np.empty(len(order)); depth[order] = (c.RACK_HEIGHT - tip_z) * 1000
    f = np.asarray(tubes.get_net_contact_forces(dt=c.PHYSICS_DT), float)
    force = np.empty((len(order), 3)); force[order] = f
    depth_log.append(depth); force_log.append(force)
depth_log, force_log = np.array(depth_log), np.array(force_log)
cv2.imwrite(str(OUT / "overview.png"), np.ascontiguousarray(np.asarray(over.get_data())[:, :, 2::-1]))

rows = []
print("横向偏开(毫米)  最终进孔深度(毫米)  几何预测(毫米)  差(毫米)  结果        最后的接触力 竖直/水平(牛)")
for i, d in enumerate(OFFSETS_MM):
    final, pred = float(depth_log[-25:, i].mean()), float(predicted_depth(d))
    f = force_log[-25:, i].mean(axis=0)
    seated = final > c.SEAT_DEPTH * 1000 - 0.5
    rows.append({"offset_mm": d, "final_depth_mm": final, "predicted_depth_mm": pred, "seated": bool(seated),
                 "final_force_N": f.tolist(), "max_force_N": float(np.linalg.norm(force_log[:, i], axis=1).max())})
    print(f"{d:8.1f} {final:18.3f} {pred:15.3f} {final - pred:9.3f}  {'下到底板' if seated else '被架子挡住'}   {f[2]:8.2f} / {np.hypot(f[0], f[1]):.2f}")
ok = all(r["seated"] == (r["offset_mm"] <= 1.0) for r in rows)
worst = max(abs(r["final_depth_mm"] - r["predicted_depth_mm"]) for r in rows)
print(f"间隙以内都下到底、间隙以外都被挡住：{'是' if ok else '否'}；深度和几何预测最大差 {worst:.3f} 毫米")
(OUT / "result.json").write_text(json.dumps({"speed": SPEED, "push_max_N": PUSH_MAX, "rows": rows, "all_as_expected": ok,
                                             "worst_depth_diff_mm": worst}, ensure_ascii=False, indent=1))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
for font in ("Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "WenQuanYi Zen Hei", "Source Han Sans SC", "SimHei", "AR PL UMing CN"):
    if any(f.name == font for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [font]; break
plt.rcParams["axes.unicode_minus"] = False
t = np.arange(len(depth_log)) * c.CONTROL_DT
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
cmap = plt.get_cmap("viridis")
for i, d in enumerate(OFFSETS_MM):
    col = cmap(i / (len(OFFSETS_MM) - 1))
    a1.plot(t, depth_log[:, i], color=col, label=f"偏开 {d:g} 毫米")
    a2.plot(t, np.linalg.norm(force_log[:, i], axis=1), color=col)
a1.axhline(c.SEAT_DEPTH * 1000, color="gray", ls="--", lw=0.8); a1.axhline(0, color="gray", ls=":", lw=0.8)
a1.set_xlabel("时间（秒）"); a1.set_ylabel("管尖进孔深度（毫米，孔口为 0）"); a1.set_title("竖直滑轨上的试管以 10 毫米/秒往下压"); a1.legend(fontsize=8, frameon=False); a1.grid(alpha=0.3)
a2.set_xlabel("时间（秒）"); a2.set_ylabel("试管受到的接触力（牛）"); a2.set_title("接触力"); a2.grid(alpha=0.3)
fig.suptitle("孔的碰撞形状测试（物理仿真，没有机械臂，不是闭环控制）", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "孔碰撞测试.png", dpi=130)
print(f"输出：{OUT}")
app.close()
