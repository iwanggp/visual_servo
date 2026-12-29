"""插试管的视觉伺服流程（手腕相机 + 架子上的码）。

只做计算，不依赖任何硬件或仿真器。图像检测和位姿估计由调用方做。

用法
    ctrl = TubeInsertController(InsertParams(insert_depth=0.03))
    每一帧：
        out = ctrl.step(tag_in_cam, hole_in_tag, tube_in_cam, J, q, q_min, q_max, qd_max, dt)
        （有力信号时再加 contact_force=...；图像有延迟时再加 q_now=...）
        把 out.qd 发给机械臂；out.status 变成 "done" 或 "failed" 后 out.qd 一直是 0。

坐标系和单位（与 pbvs.py 一致）
- 单位：米、弧度、秒。
- 相机系 c：Z 沿光轴向前，X 向右，Y 向下。
- 位姿写成 (R, t)。“A 在 B 里的位姿 (R, t)”指：A 系里的点 p 换到 B 系是 R·p + t。
- 码系 g：由位姿估计那一方定，这里不关心它的轴怎么摆，只要 hole_in_tag 用的是同一个码系。
- 孔系 h：**原点在孔口中心**（架子上表面那个平面上），**Z 轴沿孔轴指向孔里面**（下插方向）。
  X、Y 轴随便取，算法不用。
- 管系 b：**原点在管尖**（试管底端的中心），**Z 轴沿管轴、从夹爪指向管尖**（也就是下插方向）。
  X、Y 轴随便取，算法不用。
- 相机速度 (vx, vy, vz, wx, wy, wz)：相机自身坐标系里表示，参考点是相机原点。
- 雅可比 J：6×n，v_c = J·q̇，参考点是相机原点、在相机系里表示、前三行线速度后三行角速度。
  详见 joint_map.py 开头；仿真器给的世界系雅可比用 joint_map.jacobian_to_camera_frame() 换。

三个量（输出里都有，判断门槛也用它们）
- depth 深度：管尖沿孔轴的位置，孔口平面为 0，**进孔为正**，在孔口上方为负。
- lateral 横向偏差：管尖到孔轴的距离，≥ 0。
- lateral_mouth 孔口处的横向偏差：管轴穿过孔口平面的那一点到孔心的距离。管尖还没进孔时等于 lateral。
  管有倾角时，插得越深这个量和 lateral 差得越多（差 ≈ 深度 × tan 倾角）。
  下插阶段的暂停和退回门槛看的是 lateral 和 lateral_mouth 里大的那个。
- tilt 倾角：管轴和孔轴的夹角，≥ 0。
**绕孔轴的转角不控制**：试管是圆的，架子绕竖直轴转了多少度都不需要相机跟着转。

阶段（out.phase）
- "approach" 粗对准：管尖去孔口正上方 hover_height 处，同时把管轴转到和孔轴平行。
      管尖低于孔口上方 min_clearance 且横向还没对上时，先只抬高不横移。
- "align"    精对准：目标同上。横向、倾角、高度都进入 align_* 容差，并且**连续 align_hold_frames
      个看到码的帧**都满足，才进入下插。中间有一帧不满足就重新数；没看到码的帧不计数。
- "insert"   下插：沿孔轴以 insert_speed 下降，同时继续修正横向偏差和倾角。
      横向或倾角超过 insert_*_pause 时暂停下降、只修正，回到 align_* 容差内再继续；
      超过 insert_*_abort 时退回。深度到 insert_depth（差 depth_tol 以内）时结束。
- "retreat"  退回：沿孔轴退到孔口上方 hover_height，然后失败停下。
- "done"     插到深度，速度为 0。松开夹爪不归这里管。
- "failed"   失败，速度为 0。原因在 out.reason。

状态（out.status）："running"、"done"、"failed"。

原因（out.reason；运行中和成功时是 ""）
- "tag_lost"          下插之前连续 lost_time_max 秒没看到码（包括从一开始就没看到）：原地停下。
                      下插过程中连续 insert_blind_time_max 秒没看到码：退回。
- "timeout_approach"  粗对准超时：原地停下。
- "timeout_align"     精对准超时（对不准）：原地停下。
- "timeout_insert"    下插超时：退回。
- "misaligned"        下插过程中横向偏差或倾角超过 insert_*_abort：退回。
- "measurement_jump"  下插过程中重新看到码，但连续 jump_frames 帧和预测的位置差得太多
                      （架子被碰动了，或者位姿估计出错）：退回。
- "joint_limit"       有关节顶在限位上、运动被压到几乎不动，持续 stall_time 秒：
                      下插之前原地停下，下插过程中退回。
- "singular"          接近奇异、实际能给出的相机速度远小于要求的，持续 stall_time 秒：同上。
- "contact_force"     接触力连续 contact_frames 帧超过 contact_force_max（要调用方给 contact_force）：
                      下插之前原地停下，下插过程中退回。
- "contact_sustained" 下插途中小力持续接触：最近 soft_contact_window 帧里有 soft_contact_frames 帧的力超过
                      soft_contact_force（要调用方给 contact_force）：退回。
                      针对的是“管壁贴着孔壁蹭下去”，力远小于 contact_force_max、也没有卡住的情况。
- "jammed"            没有力信号也能用的保护：下插指令在走，但按实际关节角算出来的管尖下降量
                      在 jam_time 秒里不到指令的 jam_ratio：退回。
- "no_progress"       没有力信号也能用的保护：下插阶段最近 jam_net_time 秒（暂停的时间也算）里，
                      按实际关节角算出来的管尖净下降量太小：退回。
退回是否退到位看 out.retreated；退回本身超时（retreat_timeout）就原地停下，reason 保持原来的原因。

码看不到时怎么办（近距离时码可能出视野或被试管挡住）
- 每一帧都维护“码在相机系里的位姿”的估计值。看到码时用测量值修正它（按 filter_alpha 混合，
  顺便压低单帧噪声）；没看到时只靠**这一帧和上一帧的关节角之差乘雅可比**推算相机动了多少，
  把估计值挪过去（假设架子没动）。用的是实际关节角，不是发出去的速度指令。
- 下插之前：允许短时间（lost_time_max）靠推算继续走，但**进入下插的那一帧以及之前连续
  align_hold_frames 帧必须是真的看到码**。超过 lost_time_max 就停下。
- 下插过程中：允许靠推算盲插，最长 insert_blind_time_max 秒，超过就退回。
  盲插时“继续修正横向偏差”修的只是机械臂自己走偏的部分；架子在这段时间里动了是发现不了的。
- 所以相机怎么装要保证：管尖在孔口上方 hover_height 处对准时，码在画面里且没被试管挡住。
  否则永远进不了下插，会以 "tag_lost" 结束。

接触保护（不能硬插）
- contact_force：**架子（环境）作用在试管上的力**，3 维，**在相机系里表示**，单位牛。
  调用方要先把试管和夹爪自己的重力、惯性力扣掉，没有接触时应当接近 0。
  管尖顶在孔沿上往下压时，这个力大致沿孔轴反方向（指向孔外）。
  不给（None）表示没有力信号，这时只有 "jammed" 和 "no_progress" 两条保护。
- 粗对准、精对准、下插：力的大小连续 contact_frames 帧超过 contact_force_max 就算碰到了。
- 退回过程中：只看“拽住试管不让它出来”的分量（力沿孔轴指向孔里的分量），超过 contact_force_max
  就原地停下（out.retreated 是 False），不硬拔。刚开始退时还压着孔沿的那个力方向相反，不算。
- 小力持续接触（"contact_sustained"）只在下插阶段查。数的是最近 soft_contact_window 帧里超过门槛的帧数，
  不要求连续：仿真记录里有的接触是断断续续的（蹭一下、松开、再蹭）。偶尔一两帧的轻碰不算。
  到达深度的那一帧，如果窗口里还有超过门槛的帧，就不报 done，停在原处等：之后窗口清空了才报 done，
  帧数攒够了就退回。退回阶段不查这一条（退的时候管壁可能还在蹭），只保留上面“被拽住就停”。
  soft_contact_force 设成 None 就关掉这条检查。
  **这条检查只是把“误报成功”变成“如实失败”，不会修正造成偏差的原因（比如手眼标定偏差）。**
  没有力信号（contact_force=None）时查不出来。默认门槛和帧数是从仿真闭环的力记录里定的，那里的力取决于
  仿真里占位的关节阻尼，不能直接用到真机；真机力传感器的噪声和零漂也没有考虑。
- "jammed" 比的是：发出去的关节速度对应的管尖下降量（已经是限速、限位、奇异阻尼之后的），
  和下一帧关节角实际变化对应的管尖下降量。所以限速或阻尼让它走得慢、横向暂停时不下降，都不算卡住。
  只有发了下降指令的帧才记入；窗口是“最近 jam_time 那么多个发了下降指令的帧”，**中间隔着暂停也接着算**。
  这样“往下顶一下、被推开、暂停修正、再顶”这种每段都不到 jam_time 的断续卡住也能判出来
  （以前一暂停就清零，只能等下插超时）。
  机械臂跟踪速度指令有滞后时两者会有差别，jam_ratio 留了余量，测试里试了一阶滞后。
- "no_progress"（按时间看净下降量）。"jammed" 只看发了下降指令的帧，下面两种情况它判不出来
  （仿真里“孔位写错 2 毫米、没有力信号”，8 个方向里 7 个是这样，一直拖到下插超时）：
  1. 往下顶两三帧（每帧走了指令的六七成，高于 jam_ratio），横向估计超过暂停门槛，暂停一秒左右，
     这期间管尖顺着孔沿被顶回来，然后再顶。净下降接近 0，但被顶回来的量在暂停帧里，"jammed" 不算它。
  2. 碰到孔沿后横向估计停在“暂停门槛以上、退回门槛以下”，一直暂停，几乎没有下降指令。
  做法：下插阶段的每一帧（包括暂停帧）都记下管尖沿孔轴实际走了多少（和 "jammed" 一样由相邻两帧的
  关节角之差乘雅可比算出，被顶回来是负的），看最近 jam_net_time 秒的合计。同时满足两条就退回：
  a. 净下降量 < jam_net_travel；
  b. 净下降量 < jam_ratio × 这段时间“本来该下降的量”。该下降的量：下降帧按实际发出的指令算
     （已经是限速、限位、阻尼之后的）；暂停帧按最近一次下降帧的指令算（这一阶段还没下降过就按 insert_speed）；
     到了深度在等接触消失的帧算 0。
  有 b 这一条，是为了“慢但一直在走”（关节限速、奇异阻尼、下插速度设得低）不被判成卡住。
  它不区分原因：没有碰到东西、只是横向偏差一直修不回来而长时间暂停，也会触发，所以没有叫 jammed。
  代价是正常的暂停修正不能太长：按默认值（2 秒、1 毫米、下插 10 毫米/秒），连续暂停 1.9 秒左右就会被判
  （测试里 1.88 秒还能插到位，1.92 秒被判）；下插速度很低时由 b 决定，约 jam_net_time × (1 - jam_ratio) = 1.4 秒。
  需要容忍更长的暂停就把 jam_net_time 调大，触发也相应变晚（卡住后大约 jam_net_time 秒触发）。
  jam_net_time 设成 None 关掉。默认值的依据和回放结果见 test_tube_insert_jam.py。
  **没有力信号时，"jammed" 和 "no_progress" 都只能缩短压在孔沿上的时间，限制不了刚碰到时的最大力**
  （仿真里有一个方向刚碰到就是 43 牛，0.36 秒后 jammed 才触发）。

图像延迟（画面比关节角晚）
- 不处理的话：到深度、横向偏差这些判断用的都是旧画面里的位置，延迟越大插得越过头（约等于 延迟 × 下插速度）；
  卡住判断拿现在发的指令去比旧关节角的变化，延迟到 jam_time 的八成左右就会误报 jammed。
- 处理办法：调用方把 tag_in_cam、q、jacobian 三样都按**拍图时刻**配对（和以前一样），另外把**调用这一刻**的
  实际关节角作为 q_now 传进来。算法做三件事：
  1. 滤波、跳变检查、丢码时的推算，仍然在拍图时刻做（和以前完全一样）。
  2. 每帧用 (q_now - q) 乘雅可比算出相机从拍图到现在动了多少，把孔的位姿换到现在的相机系里；
     控制、各个门槛、到深度的判断、输出里的 lateral / depth / tilt / hole_in_cam 都用换过来的值。
  3. 关节限位和卡住判断用 q_now。
- jacobian 仍然对应拍图时刻的 q。第 2 步因此只是一阶近似（只有一份雅可比），延迟 20 帧时估的当前深度和
  真值差在 0.01 毫米量级（测试里有数）；反过来如果 jacobian 用当前关节角算，丢码盲插时的推算会有偏。
- 不传 q_now 时没有任何补偿，行为和以前一样。

已知的局限
- 整套流程假设架子是静止的。门槛看的是滤波后的估计值：架子小幅来回晃（测试里 ±2 毫米、1 赫兹）时，
  估计值会有 0.2 秒落在门槛里而真实偏差不在，这时会进入下插。只有接触保护能兜住。
- 单帧位姿噪声大时，精对准门槛可能一直过不了，以 "timeout_align" 结束（数值见测试第 11 组）。

调用上的要求
- 每帧调用一次，q 是拍这一帧图像时的实际关节角，J 是同一时刻的雅可比。推算相机运动要用到它们。
- 两次调用之间机械臂按上一次的 out.qd 运动 dt 秒。
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

import pbvs
from joint_map import JointMapParams, JointMapInfo, camera_twist_to_joint_velocity

RUNNING_PHASES = ("approach", "align", "insert", "retreat")


def _pose(x, name):
    """检查并取出一个位姿 (R, t)。"""
    try:
        R, t = x
        R, t = np.asarray(R, dtype=float), np.asarray(t, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} 应当是 (R, t)") from None
    if R.shape != (3, 3) or t.shape != (3,):
        raise ValueError(f"{name} 应当是 (3×3 的 R, 3 维的 t)，实际形状是 {R.shape}、{t.shape}")
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
        raise ValueError(f"{name} 里有非有限数")
    return R, t


class SoftContactDetector:
    """小力持续接触的判断：最近 window 帧里，力超过 threshold 的帧数达到 frames 就算。

    单独拿出来是为了能用录下来的力序列离线回放。threshold 为 None 时永远不触发。
    """

    def __init__(self, threshold, frames, window):
        self.threshold, self.frames = threshold, frames
        self._recent = deque(maxlen=max(1, int(window)))

    def reset(self):
        self._recent.clear()

    def update(self, force_magnitude):
        """记入这一帧的力（牛，大小），返回是否触发。"""
        if self.threshold is None:
            return False
        self._recent.append(force_magnitude > self.threshold)
        return self.count >= self.frames

    @property
    def count(self):
        """窗口里超过门槛的帧数。"""
        return sum(self._recent)


class NetDescentCheck:
    """按时间看净下降量（"no_progress" 用）。

    每帧给一对（这一帧本来该下降的量, 实际下降的量），实际量可以是负的（被顶回来）。
    窗口是最近 frames 帧，攒满以后才判断。update 返回 True 表示净下降量太小：
    实际合计 < min_travel，并且 < ratio × 该下降的合计。
    """

    def __init__(self, frames, min_travel, ratio):
        self.min_travel, self.ratio = float(min_travel), float(ratio)
        self._buf = deque(maxlen=max(1, int(frames)))

    def reset(self):
        self._buf.clear()

    def update(self, expected, actual):
        self._buf.append((float(expected), float(actual)))
        if len(self._buf) < self._buf.maxlen:
            return False
        net = sum(a for _, a in self._buf)
        return net < self.min_travel and net < self.ratio * sum(e for e, _ in self._buf)


def camera_motion_from_joints(J_prev, J_now, q_prev, q_now):
    """用相邻两帧的关节角推算相机动了多少：返回 (dR, dp)，即**现在的相机在上一帧相机系里的位姿**。

    相机在自己坐标系里的位移（6 维）≈ ½(J_prev + J_now)·(q_now - q_prev)，再按刚体运动积分。
    这是近似：关节角变化越大越不准，误差大小见测试输出。
    """
    xi = 0.5 * (J_prev + J_now) @ (q_now - q_prev)
    rho, phi = xi[:3], xi[3:]
    angle = np.linalg.norm(phi)
    K = pbvs.skew(phi)
    if angle < 1e-8:
        V = np.eye(3) + 0.5 * K
    else:
        V = (np.eye(3) + (1 - np.cos(angle)) / angle ** 2 * K
             + (angle - np.sin(angle)) / angle ** 3 * K @ K)
    return pbvs.rotvec_to_matrix(phi), V @ rho


def tip_errors(hole_in_cam, tube_in_cam):
    """孔和管都在相机系里 -> (横向偏差, 深度, 倾角, 孔口处的横向偏差)。定义见文件开头。"""
    (R_ch, t_ch), (R_ct, t_ct) = hole_in_cam, tube_in_cam
    a_h, a_t = R_ch[:, 2], R_ct[:, 2]
    e = t_ct - t_ch
    depth = float(e @ a_h)
    lateral = float(np.linalg.norm(e - depth * a_h))
    cos_tilt = float(a_t @ a_h)
    tilt = float(np.arctan2(np.linalg.norm(np.cross(a_t, a_h)), cos_tilt))
    lateral_mouth = lateral
    if depth > 0 and cos_tilt > 0.1:
        m = e - (depth / cos_tilt) * a_t          # 管轴上正好在孔口平面里的那一点（相对孔心）
        lateral_mouth = float(np.linalg.norm(m))
    return lateral, depth, tilt, lateral_mouth


def tip_servo_twist(goal_point, hole_axis, tube_in_cam, gain, axial_speed=0.0,
                    v_max=np.inf, w_max=np.inf):
    """让管尖去 goal_point、管轴转到 hole_axis 方向所需的相机速度（6 维，相机系）。

    goal_point、hole_axis 都在相机系里。axial_speed 是额外加的沿 hole_axis 的管尖速度。
    做法：把管系当成 pbvs.control() 里的“相机”，目标管系 = 当前管系绕（管轴 × 孔轴）转过倾角、
    原点放到 goal_point（绕孔轴的转角不管，所以取转得最少的那个）。pbvs.control() 给出管尖的速度
    和角速度，再换成相机原点的速度：v_c = 管尖速度 - ω × 管尖位置。
    效果：管尖在空间里朝 goal_point 走直线，转动是绕管尖转，不带着管尖横移。
    """
    R_ct, t_ct = tube_in_cam
    a_t = R_ct[:, 2]
    axis = np.cross(a_t, hole_axis)
    s, c = np.linalg.norm(axis), a_t @ hole_axis
    if s > 1e-12:
        rotvec = axis / s * np.arctan2(s, c)
    elif c > 0:
        rotvec = np.zeros(3)
    else:  # 正好反向：任取一个垂直于管轴的轴转 180 度
        rotvec = R_ct[:, 0] * np.pi
    R_goal = pbvs.rotvec_to_matrix(rotvec) @ R_ct          # 目标管系在相机系里的姿态
    R_rel = R_goal.T @ R_ct                                # 当前管系在目标管系里
    t_rel = R_goal.T @ (t_ct - np.asarray(goal_point, dtype=float))
    vel, _ = pbvs.control(R_rel, t_rel, gain)              # 管系里的 (v, ω)
    u = R_ct @ vel[:3] + axial_speed * hole_axis           # 管尖速度，换到相机系
    w = R_ct @ vel[3:]
    nu, nw = np.linalg.norm(u), np.linalg.norm(w)
    if nu > v_max:
        u = u * (v_max / nu)
    if nw > w_max:
        w = w * (w_max / nw)
    return np.concatenate([u - np.cross(w, t_ct), w])


@dataclass
class InsertParams:
    """流程参数。单位米、弧度、秒。默认值的依据见最终说明；和具体架子、试管尺寸有关的要由调用方改。"""
    # --- 目标位置 ---
    hover_height: float = 0.02          # 对准时管尖在孔口上方多高
    insert_depth: float = 0.03          # 管尖要插到孔口以下多深（由架子尺寸定，调用方要改）
    depth_tol: float = 0.0005           # 离目标深度多近算到位
    min_clearance: float = 0.005        # 管尖比孔口上方这个高度还低时，不允许横移（先抬高）
    # --- 粗对准 -> 精对准 ---
    coarse_lat_tol: float = 0.003
    coarse_tilt_tol: float = np.radians(3.0)
    coarse_height_tol: float = 0.003
    # --- 精对准 -> 下插的门槛 ---
    align_lat_tol: float = 0.001
    align_tilt_tol: float = np.radians(1.0)
    align_height_tol: float = 0.002
    align_hold_frames: int = 10
    # --- 下插过程中 ---
    insert_lat_pause: float = 0.0015
    insert_tilt_pause: float = np.radians(1.5)
    insert_lat_abort: float = 0.003
    insert_tilt_abort: float = np.radians(3.0)
    # --- 增益和速度 ---
    gain: float = 1.0                   # 误差按 ė = -gain·e 衰减，1/秒
    v_max: float = 0.05                 # 管尖线速度上限，米/秒
    w_max: float = 0.3                  # 角速度上限，弧度/秒
    insert_speed: float = 0.01          # 下插速度，米/秒
    retreat_speed: float = 0.02         # 退回速度，米/秒
    axial_gain: float = 5.0             # 快到深度（或退回快到位）时按 axial_gain·剩余距离 减速，1/秒
    # --- 码的估计 ---
    filter_alpha: float = 0.1           # 看到码时，估计值往测量值挪多少（1 = 直接用测量值）
    lost_time_max: float = 0.5          # 下插之前最多允许连续多久看不到码
    insert_blind_time_max: float = 6.0  # 下插过程中最多允许连续多久看不到码
    jump_pos: float = 0.005             # 测量值和预测值的位置差超过它算“跳变”
    jump_rot: float = np.radians(5.0)   # 同上，姿态
    jump_frames: int = 3                # 下插中连续这么多帧跳变就退回
    # --- 超时 ---
    approach_timeout: float = 20.0
    align_timeout: float = 10.0
    insert_timeout: float = 15.0
    retreat_timeout: float = 10.0
    # --- 走不动的判断 ---
    stall_time: float = 0.5             # 持续这么久走不动就算失败
    stall_ratio: float = 0.2            # 实际相机速度在要求方向上的分量不到这个比例算走不动
    # --- 接触保护（门槛都没有实测依据，要在仿真里看了实际的力和跟踪情况再定） ---
    contact_force_max: float = 5.0      # 牛
    contact_frames: int = 2             # 连续这么多帧超过才算，防单帧尖峰
    soft_contact_force: float = 0.2     # 小力持续接触的门槛，牛；None = 不查
    soft_contact_frames: int = 5        # 窗口里超过门槛的帧数到这么多就退回
    soft_contact_window: int = 25       # 窗口长度，帧
    jam_time: float = 0.5               # 看多长一段时间的下降量
    jam_ratio: float = 0.3              # 实际下降量不到指令的这个比例算卡住
    jam_min_travel: float = 0.001       # 这段时间里指令下降量不到这么多就不判断，米
    jam_net_time: float = 2.0           # "no_progress" 看多长一段时间的净下降量（含暂停），秒；None 表示不查
    jam_net_travel: float = 0.001       # 这段时间里净下降量不到这么多（并且不到该下降量的 jam_ratio）就退回，米
    # --- 关节映射 ---
    joint: JointMapParams = field(default_factory=JointMapParams)


@dataclass
class StepResult:
    """TubeInsertController.step 的返回值。"""
    qd: np.ndarray          # n 维关节速度指令，弧度/秒
    v_cam: np.ndarray       # 6 维，这一步实际发出去的相机速度 J·qd
    v_cam_desired: np.ndarray  # 6 维，限速限位之前想要的相机速度
    phase: str              # "approach" / "align" / "insert" / "retreat" / "done" / "failed"
    status: str             # "running" / "done" / "failed"
    reason: str             # 失败（或正在退回）的原因，见文件开头；否则 ""
    retreated: bool         # 失败时：是否已经退回到孔口上方
    tag_seen: bool          # 这一帧调用方有没有给码的位姿
    lost_time: float        # 已经连续多久没看到码，秒
    lateral: float          # 管尖到孔轴的距离，米；还没有估计值时是 nan
    lateral_mouth: float    # 管轴在孔口平面处到孔心的距离，米；管尖没进孔时等于 lateral
    depth: float            # 管尖沿孔轴的位置，进孔为正，米；同上
    tilt: float             # 管轴和孔轴的夹角，弧度；同上
    hold_count: int         # 精对准已经连续满足门槛的帧数
    descending: bool        # 这一帧是否在往下插（下插阶段里暂停修正时是 False）
    t_phase: float          # 当前阶段已经过的时间，秒
    t_total: float          # 总时间，秒
    hole_in_cam: tuple      # 用来控制的孔位姿估计 (R, t)（孔在相机系里）；没有时是 None
    joint: JointMapInfo     # 关节映射的附带信息


class TubeInsertController:
    """插试管流程的状态机。一次插入用一个对象；重新插要么新建，要么调 reset()。"""

    def __init__(self, params=None):
        self.params = params if params is not None else InsertParams()
        self.reset()

    def reset(self):
        """回到最开始（粗对准，没有任何码的估计）。"""
        self.phase = "approach"
        self.reason = ""
        self.retreated = False
        self.t_phase = 0.0
        self.t_total = 0.0
        self.tag_est = None        # 码在相机系里的位姿估计 (R, t)
        self.lost_time = 0.0
        self.hold_count = 0
        self.jump_count = 0
        self.stall_acc = 0.0
        self.paused = False        # 下插阶段里是否因为偏差大而暂停下降
        self.contact_count = 0
        p = self.params
        self._soft = SoftContactDetector(p.soft_contact_force, p.soft_contact_frames, p.soft_contact_window)
        self._jam = deque()        # 每帧一对（指令的管尖下降量, 实际的管尖下降量）
        self._axial_cmd = None     # 上一帧发出去的指令对应的管尖下降量和当时的 (孔轴, 管尖)
        self._net = None           # NetDescentCheck，第一次用到时按 dt 建
        self._net_ref = None       # 上一帧（下插阶段）的 (该下降的量, 孔轴, 管尖)，暂停帧也记
        self._last_cmd = None      # 这一阶段最近一次下降帧的指令下降量
        self._prev_q = None
        self._prev_J = None
        self._prev_q_cmd = None

    # ---------- 内部 ----------

    def _set_phase(self, phase):
        self.phase = phase
        self.t_phase = 0.0
        self.stall_acc = 0.0
        self.contact_count = 0
        self._soft.reset()
        self._jam.clear()
        self._axial_cmd = None
        self._net = None
        self._net_ref = None
        self._last_cmd = None

    def _fail(self, reason):
        """出问题：下插过程中 -> 退回；其他时候 -> 原地停下。退回过程中再出问题 -> 原地停下。"""
        if self.phase == "insert":
            self.reason = reason
            self._set_phase("retreat")
        else:
            if not self.reason:
                self.reason = reason
            self._set_phase("failed")

    def _update_estimate(self, tag_in_cam, motion):
        """推算 + 用测量修正。motion 是相机这一帧相对上一帧的运动。返回这一帧的测量是不是“跳变”。"""
        p = self.params
        if self.tag_est is not None and motion is not None:
            dR, dp = motion
            R, t = self.tag_est
            self.tag_est = (dR.T @ R, dR.T @ (t - dp))

        if tag_in_cam is None:
            return False
        R_m, t_m = tag_in_cam
        if self.tag_est is None:
            self.tag_est = (R_m.copy(), t_m.copy())
            return False
        R, t = self.tag_est
        d_rot = pbvs.matrix_to_rotvec(R.T @ R_m)
        jump = np.linalg.norm(t_m - t) > p.jump_pos or np.linalg.norm(d_rot) > p.jump_rot
        if jump:
            if self.phase in ("insert", "retreat"):
                self.jump_count += 1          # 不采纳这一帧，继续用推算值
            else:
                self.tag_est = (R_m.copy(), t_m.copy())   # 还没下插：直接换成新的测量，重新数帧
                self.hold_count = 0
            return True
        self.jump_count = 0
        a = p.filter_alpha
        self.tag_est = (R @ pbvs.rotvec_to_matrix(a * d_rot), t + a * (t_m - t))
        return False

    def _result(self, qd, v_des, info, tag_seen, errors, hole, descending):
        status = "done" if self.phase == "done" else "failed" if self.phase == "failed" else "running"
        lateral, depth, tilt, lateral_mouth = errors
        return StepResult(qd=qd, v_cam=info.v_cam, v_cam_desired=v_des, phase=self.phase, status=status,
                          reason=self.reason, retreated=self.retreated, tag_seen=tag_seen,
                          lost_time=self.lost_time, lateral=lateral, lateral_mouth=lateral_mouth, depth=depth, tilt=tilt,
                          hold_count=self.hold_count, descending=descending, t_phase=self.t_phase,
                          t_total=self.t_total, hole_in_cam=hole, joint=info)

    # ---------- 每帧 ----------

    def step(self, tag_in_cam, hole_in_tag, tube_in_cam, jacobian, q, q_min, q_max, qd_max, dt,
             contact_force=None, q_now=None):
        """走一帧。

        tag_in_cam:  码在相机系里的位姿估计 (R, t)；这一帧没看到码就给 None。
        hole_in_tag: 孔在码系里的位姿 (R, t)。孔系：原点在孔口中心，Z 轴沿孔轴指向孔里。
        tube_in_cam: 管在相机系里的位姿 (R, t)。管系：原点在管尖，Z 轴沿管轴从夹爪指向管尖。
        jacobian:    6×n 相机雅可比，v_c = J·q̇，约定见 joint_map.py 开头。
        q:           n 维，拍这一帧时的实际关节角，弧度。
        q_min, q_max: n 维关节限位，弧度。
        qd_max:      n 维或一个数，关节速度上限，弧度/秒。
        dt:          时间步长，秒。
        contact_force: 可选。架子作用在试管上的力，3 维，相机系，牛，已扣掉重力；没有力信号给 None。
        q_now:       可选。n 维，**调用 step 这一刻**的实际关节角。图像有延迟时给它，用来把估计值从拍图时刻
                     推到现在（见文件开头“图像延迟”）。不给就当作没有延迟，行为和以前一样。

        返回 StepResult。输入形状不对或含非有限数时抛 ValueError。
        """
        p = self.params
        if tag_in_cam is not None:
            tag_in_cam = _pose(tag_in_cam, "tag_in_cam")
        R_gh, t_gh = _pose(hole_in_tag, "hole_in_tag")
        tube = _pose(tube_in_cam, "tube_in_cam")
        J = np.asarray(jacobian, dtype=float)
        q = np.asarray(q, dtype=float)
        zero = np.zeros(6)
        # 用零速度过一遍关节映射：检查 J、q、限位这些输入，并拿到 sigma_min
        q_cmd = q                         # 发指令这一刻的关节角：限位、卡住判断用它
        if q_now is not None:
            q_cmd = np.asarray(q_now, dtype=float)
            if q_cmd.shape != q.shape or not np.all(np.isfinite(q_cmd)):
                raise ValueError("q_now 应当和 q 一样长，且都是有限数")
        qd0, info0 = camera_twist_to_joint_velocity(zero, J, q_cmd, q_min, q_max, qd_max, dt, p.joint)

        force = None
        if contact_force is not None:
            force = np.asarray(contact_force, dtype=float)
            if force.shape != (3,) or not np.all(np.isfinite(force)):
                raise ValueError("contact_force 应当是 3 维的有限数")

        tag_seen = tag_in_cam is not None
        running = self.phase in RUNNING_PHASES
        motion, prev_J = None, self._prev_J
        if self._prev_q is not None:
            if self._prev_q.shape != q.shape:
                raise ValueError("关节数和上一帧不一样")
            motion = camera_motion_from_joints(self._prev_J, J, self._prev_q, q)
        self._prev_q, self._prev_J = q.copy(), J.copy()
        # 上一帧的下插指令实际走了多少：看相邻两次“发指令时刻”的关节角之差（没给 q_now 时就是 q 之差）
        motion_cmd = motion
        if q_now is not None and self._prev_q_cmd is not None:
            motion_cmd = camera_motion_from_joints(prev_J, J, self._prev_q_cmd, q_cmd)
        self._prev_q_cmd = q_cmd.copy()
        if self._axial_cmd is not None and motion_cmd is not None:
            cmd, a_prev, tip_prev = self._axial_cmd
            self._jam.append((cmd, float(a_prev @ (motion_cmd[0] @ tip_prev + motion_cmd[1] - tip_prev))))
            while len(self._jam) > max(1, int(np.ceil(p.jam_time / dt))):
                self._jam.popleft()
        self._axial_cmd = None
        no_progress = False
        if self._net_ref is not None and motion_cmd is not None and p.jam_net_time is not None:
            expected, a_prev, tip_prev = self._net_ref
            if self._net is None:
                self._net = NetDescentCheck(np.ceil(p.jam_net_time / dt), p.jam_net_travel, p.jam_ratio)
            no_progress = self._net.update(
                expected, float(a_prev @ (motion_cmd[0] @ tip_prev + motion_cmd[1] - tip_prev)))
        self._net_ref = None
        jump = self._update_estimate(tag_in_cam, motion)
        if running:
            self.t_phase += dt
            self.t_total += dt
            self.lost_time = 0.0 if tag_seen else self.lost_time + dt

        hole, errors = None, (float("nan"),) * 4
        if self.tag_est is not None:
            R_cg, t_cg = self.tag_est
            hole = (R_cg @ R_gh, R_cg @ t_gh + t_cg)
            if q_now is not None:
                # 估计值是拍图时刻相机系里的；相机从那时到现在又动了，把孔的位姿换到现在的相机系里。
                # 只有一份雅可比（拍图时刻的），所以这一步是一阶近似，误差大小见 test_tube_insert_delay.py
                dR, dp = camera_motion_from_joints(J, J, q, q_cmd)
                hole = (dR.T @ hole[0], dR.T @ (hole[1] - dp))
            errors = tip_errors(hole, tube)
        lateral, depth, tilt, lateral_mouth = errors
        gate_lat = max(lateral, lateral_mouth)   # 下插时的门槛看管尖和孔口两处里偏得多的

        # ---- 接触保护 ----
        if force is not None and running:
            if self.phase == "retreat":
                over = hole is not None and force @ hole[0][:, 2] > p.contact_force_max
            else:
                over = np.linalg.norm(force) > p.contact_force_max
            self.contact_count = self.contact_count + 1 if over else 0
            if self.contact_count >= p.contact_frames:
                self._fail("contact_force")
            elif self.phase == "insert" and self._soft.update(float(np.linalg.norm(force))):
                self._fail("contact_sustained")
        if self.phase == "insert" and len(self._jam) * dt >= p.jam_time:
            cmd_sum = sum(c for c, _ in self._jam)
            act_sum = sum(a for _, a in self._jam)
            if cmd_sum > p.jam_min_travel and act_sum < p.jam_ratio * cmd_sum:
                self._fail("jammed")
        if self.phase == "insert" and no_progress:
            self._fail("no_progress")

        # ---- 再决定阶段怎么变 ----
        if self.phase in ("approach", "align"):
            if self.lost_time > p.lost_time_max:
                self._fail("tag_lost")
            elif self.phase == "approach" and self.t_phase > p.approach_timeout:
                self._fail("timeout_approach")
            elif self.phase == "align" and self.t_phase > p.align_timeout:
                self._fail("timeout_align")
        if self.phase == "approach" and hole is not None:
            if (lateral < p.coarse_lat_tol and tilt < p.coarse_tilt_tol
                    and abs(depth + p.hover_height) < p.coarse_height_tol):
                self._set_phase("align")
                self.hold_count = 0
        inserting = self.phase == "insert"       # 这一帧一开始就在下插（刚从精对准转过来的不算）
        if self.phase == "align":
            in_tol = (lateral < p.align_lat_tol and tilt < p.align_tilt_tol
                      and abs(depth + p.hover_height) < p.align_height_tol)
            if not in_tol:
                self.hold_count = 0
            elif tag_seen and not jump:
                self.hold_count += 1
            if self.hold_count >= p.align_hold_frames and tag_seen and not jump:
                self._set_phase("insert")
                self.paused = False
                self.jump_count = 0
        at_depth = inserting and self.phase == "insert" and depth >= p.insert_depth - p.depth_tol
        if inserting and self.phase == "insert":
            if at_depth and self._soft.count == 0:
                self._set_phase("done")
            elif gate_lat > p.insert_lat_abort or tilt > p.insert_tilt_abort:
                self._fail("misaligned")
            elif self.jump_count >= p.jump_frames:
                self._fail("measurement_jump")
            elif self.lost_time > p.insert_blind_time_max:
                self._fail("tag_lost")
            elif self.t_phase > p.insert_timeout:
                self._fail("timeout_insert")
            elif gate_lat > p.insert_lat_pause or tilt > p.insert_tilt_pause:
                self.paused = True
            elif gate_lat < p.align_lat_tol and tilt < p.align_tilt_tol:
                self.paused = False
        if self.phase == "retreat":
            if depth <= -p.hover_height + p.align_height_tol:
                self.retreated = True
                self._set_phase("failed")
            elif self.t_phase > p.retreat_timeout:
                self._set_phase("failed")

        # ---- 再算这一帧想要的相机速度 ----
        v_des, descending = zero, False
        if self.phase in RUNNING_PHASES and hole is not None:
            R_ch, t_ch = hole
            a_h = R_ch[:, 2]
            on_axis = t_ch + depth * a_h                  # 孔轴上和管尖同一深度的点
            if self.phase in ("approach", "align"):
                goal = t_ch - p.hover_height * a_h
                if depth > -p.min_clearance and lateral > p.coarse_lat_tol:
                    goal = goal + (tube[1] - on_axis)     # 太低又没对上：只抬高，不横移
                v_des = tip_servo_twist(goal, a_h, tube, p.gain, 0.0, p.v_max, p.w_max)
            elif self.phase == "insert":
                speed = 0.0
                if not self.paused and not at_depth:   # 到了深度但还在接触：停在原处等，不再往下
                    speed = min(p.insert_speed, p.axial_gain * (p.insert_depth - depth))
                    descending = True
                v_des = tip_servo_twist(on_axis, a_h, tube, p.gain, speed, p.v_max, p.w_max)
            else:  # retreat
                speed = -min(p.retreat_speed, p.axial_gain * (depth + p.hover_height))
                v_des = tip_servo_twist(on_axis, a_h, tube, p.gain, speed, p.v_max, p.w_max)

        qd, info = qd0, info0
        if np.any(v_des != 0):
            qd, info = camera_twist_to_joint_velocity(v_des, J, q_cmd, q_min, q_max, qd_max, dt, p.joint)
            # 走不动的判断：实际相机速度在要求方向上的分量太小，而且原因是限位或奇异（单纯限速不算）
            ratio = (info.v_cam @ v_des) / (v_des @ v_des)
            cause = ("joint_limit" if info.limiting_kind == "position"
                     else "singular" if info.damping > 0 else "")
            if ratio < p.stall_ratio and cause and np.linalg.norm(v_des) > 1e-4:
                self.stall_acc += dt
                if self.stall_acc >= p.stall_time:
                    self._fail(cause)     # 这一帧先停住；如果是转入退回，下一帧开始退
                    qd, info, v_des, descending = qd0, info0, zero, False
            else:
                self.stall_acc = 0.0
        if descending:
            tip_vel = info.v_cam[:3] + np.cross(info.v_cam[3:], tube[1])
            self._axial_cmd = (float(tip_vel @ hole[0][:, 2]) * dt, hole[0][:, 2].copy(), tube[1].copy())
            self._last_cmd = self._axial_cmd[0]
        if self.phase == "insert" and hole is not None:
            expected = 0.0                       # 到了深度在等接触消失，或者这一帧因为走不动被停住
            if descending:
                expected = self._axial_cmd[0]
            elif self.paused:
                expected = self._last_cmd if self._last_cmd is not None else p.insert_speed * dt
            self._net_ref = (expected, hole[0][:, 2].copy(), tube[1].copy())
        return self._result(qd, v_des, info, tag_seen, errors, hole, descending)
