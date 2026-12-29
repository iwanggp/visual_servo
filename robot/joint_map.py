"""相机速度 -> 关节速度：带阻尼的最小二乘，加关节速度上限和关节限位。

只做计算，不依赖任何硬件或仿真器。雅可比由调用方给，这里不做运动学。

雅可比 J 的约定（camera_twist_to_joint_velocity 和 tube_insert.py 都用这一种）
- 形状 6×n，n 是关节数。满足  v_c = J · q̇。
- v_c = (vx, vy, vz, wx, wy, wz)，和 pbvs.py 一样：**前三行是线速度，后三行是角速度**。
- **参考点是相机坐标系原点**（光心）：线速度是这个点的速度。
- **在相机自身坐标系里表示**（Z 沿光轴向前，X 向右，Y 向下），不是基座系也不是世界系。
- 单位：线速度 米/秒，角速度 弧度/秒，q̇ 弧度/秒（移动关节则是 米/秒）。

仿真器给的雅可比一般是“某个连杆原点的速度，在世界系里表示”，用
jacobian_to_camera_frame() 换成上面这种。
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class JointMapParams:
    """关节映射的参数。取值依据见 robot/test_tube_insert.py 的输出和最终说明。"""
    # 奇异处理：J 的最小奇异值低于 sigma_threshold 时开始加阻尼，越接近奇异阻尼越大，
    # 最大到 damping_max。注意 J 的前三行是米、后三行是弧度，奇异值是两种单位混在一起的数，
    # 换一台尺寸差别大的机械臂要重新看这两个值。
    sigma_threshold: float = 0.05
    damping_max: float = 0.05
    # 关节限位：离限位 limit_margin 以内不再往限位方向走；
    # 从离限位 limit_margin + limit_buffer 处开始，允许的朝限位方向的速度线性减到 0。
    limit_margin: float = 0.02   # 弧度
    limit_buffer: float = 0.10   # 弧度


@dataclass
class JointMapInfo:
    """camera_twist_to_joint_velocity 的附带信息。"""
    scale: float          # 整体缩放系数，0 ~ 1。1 表示没有被限速或限位压低
    limiting_joint: int   # 决定 scale 的关节下标；scale = 1 时是 -1
    limiting_kind: str    # "none"、"speed"（关节速度上限）、"position"（靠近关节限位）
    sigma_min: float      # J 的最小奇异值
    damping: float        # 这一步用的阻尼系数 μ；0 表示没加阻尼
    v_cam: np.ndarray     # 实际发出去的相机速度 J · q̇（6 维）
    twist_error: float    # |J·q̇ - 要求的相机速度| / |要求的相机速度|；要求的速度为 0 时是 0


def jacobian_to_camera_frame(J_ref, R_ref_cam, r_ref_to_cam):
    """把“参考点 P 的速度、在参考系 F 里表示”的雅可比换成本文件约定的相机雅可比。

    J_ref: 6×n，前三行线速度、后三行角速度，都在 F 系（比如世界系或基座系）里表示，
           线速度是 P 点（比如末端连杆原点）的速度。
    R_ref_cam: 3×3，相机在 F 系里的姿态（相机系里的向量乘它换到 F 系）。
    r_ref_to_cam: 3 维，从 P 点指向相机原点的向量，在 F 系里表示，单位米。
    返回 6×n 的相机雅可比。
    """
    J_ref = np.asarray(J_ref, dtype=float)
    R = np.asarray(R_ref_cam, dtype=float)
    r = np.asarray(r_ref_to_cam, dtype=float)
    if J_ref.ndim != 2 or J_ref.shape[0] != 6:
        raise ValueError(f"J_ref 应当是 6×n，实际形状是 {J_ref.shape}")
    if R.shape != (3, 3) or r.shape != (3,):
        raise ValueError("R_ref_cam 应当是 3×3，r_ref_to_cam 应当是 3 维")
    Jv, Jw = J_ref[:3], J_ref[3:]
    # 相机原点的速度 = P 点速度 + ω × r；再把两个向量都换到相机系
    Jv_cam = Jv + np.cross(Jw.T, r).T
    return np.vstack([R.T @ Jv_cam, R.T @ Jw])


def camera_twist_to_joint_velocity(v_cam, J, q, q_min, q_max, qd_max, dt, params=None):
    """相机速度 -> 关节速度。

    v_cam: 6 维，要求的相机速度（相机自身坐标系）。
    J: 6×n 相机雅可比，约定见文件开头。
    q, q_min, q_max: n 维，当前关节角和上下限，弧度。
    qd_max: n 维或一个数，关节速度上限（绝对值），弧度/秒。
    dt: 时间步长，秒。用来保证一步之内走不过限位。
    params: JointMapParams，不给就用默认值。

    做法
    1. q̇ = Jᵀ (J Jᵀ + μ² I)⁻¹ v_cam。离奇异远时 μ = 0，就是普通的最小二乘解。
    2. 每个关节有一个允许的速度范围：不超过 ±qd_max，靠近限位时朝限位方向的上限减到 0。
    3. 只要有一个关节超出范围，**所有关节按同一个系数缩小**，所以相机速度的方向不变、只是变慢。
       代价：有一个关节顶在限位上还要往外走时，整个运动会停住（scale = 0），由上层判断并停下。

    返回 (q̇ n 维, JointMapInfo)。
    输入形状不对或含非有限数时抛 ValueError。
    """
    p = params if params is not None else JointMapParams()
    v_cam = np.asarray(v_cam, dtype=float)
    J = np.asarray(J, dtype=float)
    if v_cam.shape != (6,):
        raise ValueError(f"v_cam 应当是 6 维，实际形状是 {v_cam.shape}")
    if J.ndim != 2 or J.shape[0] != 6:
        raise ValueError(f"J 应当是 6×n，实际形状是 {J.shape}")
    n = J.shape[1]
    q, q_min, q_max = (np.asarray(x, dtype=float) for x in (q, q_min, q_max))
    for name, x in (("q", q), ("q_min", q_min), ("q_max", q_max)):
        if x.shape != (n,):
            raise ValueError(f"{name} 应当是 {n} 维，实际形状是 {x.shape}")
    qd_max = np.asarray(qd_max, dtype=float)
    if qd_max.size == 1:
        qd_max = np.full(n, qd_max.item())
    elif qd_max.shape != (n,):
        raise ValueError(f"qd_max 应当是一个数或 {n} 维，实际形状是 {qd_max.shape}")
    for name, x in (("v_cam", v_cam), ("J", J), ("q", q), ("q_min", q_min), ("q_max", q_max),
                    ("qd_max", qd_max)):
        if not np.all(np.isfinite(x)):
            raise ValueError(f"{name} 里有非有限数")
    if np.any(qd_max <= 0) or not dt > 0:
        raise ValueError("qd_max 和 dt 必须是正数")
    if np.any(q_max <= q_min):
        raise ValueError("q_max 必须大于 q_min")

    # 1. 带阻尼的最小二乘，用奇异值分解写：q̇ = Σ σ/(σ²+μ²) · v_i · (u_iᵀ v_cam)
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    sigma_min = float(S.min())
    if sigma_min >= p.sigma_threshold:
        mu2 = 0.0
    else:
        mu2 = p.damping_max ** 2 * (1.0 - (sigma_min / p.sigma_threshold) ** 2)
    if mu2 > 0:
        coef = S / (S ** 2 + mu2)
    else:
        coef = 1.0 / S
    qd = Vt.T @ (coef * (U.T @ v_cam))

    # 2. 每个关节允许的速度范围 [lower, upper]
    room_up = q_max - p.limit_margin - q      # 往上还能走多少（可以是负的：已经越过了）
    room_dn = q - q_min - p.limit_margin
    upper = qd_max * np.clip(room_up / p.limit_buffer, 0.0, 1.0)
    lower = -qd_max * np.clip(room_dn / p.limit_buffer, 0.0, 1.0)
    upper = np.minimum(upper, np.maximum(room_up, 0.0) / dt)   # 一步之内走不过去
    lower = np.maximum(lower, -np.maximum(room_dn, 0.0) / dt)

    # 3. 统一缩放
    scale, joint, kind = 1.0, -1, "none"
    for i in range(n):
        if abs(qd[i]) < 1e-9:
            continue
        bound = upper[i] if qd[i] > 0 else lower[i]
        if abs(qd[i]) > abs(bound):
            s = abs(bound) / abs(qd[i])
            if s < scale:
                scale, joint = s, i
                kind = "position" if abs(bound) < qd_max[i] else "speed"
    qd = qd * scale

    v_out = J @ qd
    norm = np.linalg.norm(v_cam)
    err = float(np.linalg.norm(v_out - v_cam) / norm) if norm > 0 else 0.0
    return qd, JointMapInfo(scale=float(scale), limiting_joint=joint, limiting_kind=kind,
                            sigma_min=sigma_min, damping=float(np.sqrt(mu2)), v_cam=v_out,
                            twist_error=err)
