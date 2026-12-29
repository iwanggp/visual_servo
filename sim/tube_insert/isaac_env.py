"""在 Isaac Sim 里打开插试管的场景并提供一组读写接口。几个仿真脚本共用。

读到的东西分两类，分开两个函数拿，不混在一起：
- observe()：控制器在真机上也能拿到的量——手腕相机图像、实际关节角、关节速度、试管上的接触力。
- truth()：只有仿真里才有的真值——相机、码、管尖在世界里的真实位姿。只用来摆场景和评分，
  不能传给检测或控制。

用法：
    from isaac_env import start_app, Env
    app = start_app(headless=True)
    env = Env(app, usd_path)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as c  # noqa: E402
import kin  # noqa: E402

scene = None       # scene.py 要用 pxr，必须等 Isaac 启动之后才能导入（否则 USD 的动态库会装错），由 start_app() 填上

ROOT = Path(__file__).resolve().parents[2]
SUPERSAMPLE = 2


def start_app(headless=True):
    global scene
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": headless, "width": 1280, "height": 720})
    import scene as scene_module
    scene = scene_module
    return app


class Env:
    def __init__(self, app, usd_path, overview_res=(1280, 720), settle=60):
        import carb
        import omni.replicator.core as rep
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import RigidPrim, SingleArticulation
        from pxr import UsdGeom

        self.app, self.UsdGeom = app, UsdGeom
        carb.settings.get_settings().set("/app/viewport/grid/enabled", False)
        omni.usd.get_context().open_stage(str(usd_path))
        for _ in range(10):
            app.update()
        self.stage = omni.usd.get_context().get_stage()
        self.world = World(stage_units_in_meters=1.0, physics_dt=c.PHYSICS_DT, rendering_dt=c.CONTROL_DT)
        self.world.reset()
        self.robot = SingleArticulation(prim_path=scene.ARM, name="arm")
        self.robot.initialize()
        names = list(self.robot.dof_names)
        assert names == c.JOINT_NAMES, f"关节顺序和 config 不一致：{names}"
        self.tube = RigidPrim(prim_paths_expr=scene.TUBE, name="tube", track_contact_forces=True, max_contact_count=16)
        self.tube.initialize()
        self.tool = RigidPrim(prim_paths_expr=f"{scene.ARM}/tool", name="tool")
        self.tool.initialize()
        self.rack_op = UsdGeom.Xformable(self.stage.GetPrimAtPath(scene.RACK)).GetOrderedXformOps()[0]
        self._wrist = rep.AnnotatorRegistry.get_annotator("rgb")
        # 按 2 倍分辨率渲染、再按面积平均缩回 640×480：相当于每个像素对它覆盖的那一小块求平均（真实传感器就是这样）。
        # 直接按 640×480 渲染时，实时渲染器的抗锯齿会把码的边缘抹糊。
        self._wrist.attach(rep.create.render_product(scene.CAMERA, (c.IMG_W * SUPERSAMPLE, c.IMG_H * SUPERSAMPLE)))
        self._over = None
        if overview_res:
            self._over = rep.AnnotatorRegistry.get_annotator("rgb")
            self._over.attach(rep.create.render_product(scene.OVERVIEW, overview_res))
            self._close = rep.AnnotatorRegistry.get_annotator("rgb")
            self._close.attach(rep.create.render_product(scene.CLOSEUP, overview_res))
        self.physics_steps = 0
        # 渲染是异步的：两次 step 之间隔得太短（十几毫秒）时，读到的画面有时是 1 帧前的、有时是 2 帧前的，随机器快慢变
        # （measure_lag.py 量的）。min_gap > 0 时，每次 step 之前先等到“离上一次 step 结束至少这么多秒”，画面就固定晚 1 帧。
        self.min_gap, self._last_step_end = 0.0, 0.0
        self.world.add_physics_callback("count", lambda dt: setattr(self, "physics_steps", self.physics_steps + 1))
        self.step(settle)

    # ---------- 摆场景（用到真值的地方只有这里和 truth()） ----------
    def set_rack(self, T_W_T):
        self.rack_op.Set(scene.gf(T_W_T))

    def teleport(self, q):
        """直接把关节角设成 q、速度清零（瞬移，不是运动过去的）。只在摆静态画面时用。"""
        q = np.asarray(q, dtype=np.float32)
        self.robot.set_joint_positions(q)
        self.robot.set_joint_velocities(np.zeros_like(q))
        self.command(np.zeros(c.N_JOINTS))

    # ---------- 控制 ----------
    def command(self, qd):
        """关节速度指令（弧度/秒）。关节是速度驱动。"""
        from isaacsim.core.utils.types import ArticulationAction
        self.robot.get_articulation_controller().apply_action(
            ArticulationAction(joint_velocities=np.asarray(qd, dtype=np.float32)))

    def step(self, n=1, render=True):
        """走 n 个控制周期（每个 0.02 秒 = 4 个物理步），每个周期渲染一次。"""
        import time
        for _ in range(n):
            if self.min_gap and render:
                wait = self.min_gap - (time.perf_counter() - self._last_step_end)
                if wait > 0:
                    time.sleep(wait)
            self.world.step(render=render)
            self._last_step_end = time.perf_counter()

    # ---------- 控制器也能拿到的量 ----------
    def q(self):
        return np.asarray(self.robot.get_joint_positions(), dtype=float)

    def qd(self):
        return np.asarray(self.robot.get_joint_velocities(), dtype=float)

    def wrist_image(self):
        """手腕相机的图（BGR，480×640）。"""
        import cv2
        data = np.asarray(self._wrist.get_data())
        return cv2.resize(np.ascontiguousarray(data[:, :, 2::-1]), (c.IMG_W, c.IMG_H), interpolation=cv2.INTER_AREA)

    def overview_image(self):
        data = np.asarray(self._over.get_data())
        return np.ascontiguousarray(data[:, :, 2::-1])

    def closeup_image(self):
        data = np.asarray(self._close.get_data())
        return np.ascontiguousarray(data[:, :, 2::-1])

    def contact_force_cam(self, q=None):
        """架子作用在试管上的力，换到相机系（robot/tube_insert.py 的 contact_force）。
        相机朝向由关节角用正运动学算，不用真值。接触力本身不含重力（只是接触的冲量 ÷ 时间）。"""
        R_W_C = (kin.fk(self.q() if q is None else q) @ c.T_E_C)[:3, :3]
        return R_W_C.T @ self.contact_force_world()

    def contact_force_world(self):
        """架子（和桌面）作用在试管上的合力，世界坐标，牛。是最近一个物理步的平均值。"""
        f = self.tube.get_net_contact_forces(dt=c.PHYSICS_DT)
        return np.asarray(f, dtype=float).reshape(-1, 3)[0]

    # ---------- 真值：只给评分和摆场景用 ----------
    def _pose(self, prim_view):
        from scipy.spatial.transform import Rotation
        pos, quat = prim_view.get_world_poses()
        pos, quat = np.asarray(pos, float).reshape(-1, 3)[0], np.asarray(quat, float).reshape(-1, 4)[0]
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()     # Isaac 给的是 w,x,y,z
        T[:3, 3] = pos
        return T

    def truth(self):
        """真值，全部从物理引擎读出来的刚体位姿算（不是从关节角用自己的正运动学算）。"""
        T_W_E = self._pose(self.tool)
        T_W_T = scene.from_gf(self.rack_op.Get())
        T_W_C = T_W_E @ c.T_E_C
        T_W_P = self._pose(self.tube) @ np.linalg.inv(scene.T_G_TUBE) @ c.T_G_P
        return {"T_W_E": T_W_E, "T_W_C": T_W_C, "T_W_T": T_W_T, "T_W_P": T_W_P,
                "T_C_T": np.linalg.inv(T_W_C) @ T_W_T}

    def usd_camera_pose(self):
        """渲染器实际用的相机位姿（从 USD 里读），换成本项目的相机系。只用来核对 truth() 里的 T_W_C。"""
        import omni.usd
        m = scene.from_gf(omni.usd.get_world_transform_matrix(self.stage.GetPrimAtPath(scene.CAMERA)))
        return m @ np.diag([1.0, -1.0, -1.0, 1.0])
