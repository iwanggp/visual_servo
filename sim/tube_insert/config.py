"""插试管场景的全部尺寸和坐标约定。只依赖 numpy，仿真、检测、评分都从这里取数。

这里的数都是“设计值”（图纸上知道的东西），不是仿真运行时的真值：
检测和控制可以用这里的数；仿真里架子实际被挪到了哪里，这里没有，也不该有。

坐标系（全部右手系，单位米；位姿 T_A_B 是 4×4 矩阵，表示“B 在 A 里的位姿”：p_A = T_A_B · p_B）

    W  世界 = 机械臂基座。原点在基座底面中心（桌面上），X 向前（朝架子），Z 向上。
    E  末端 = 法兰面中心，Z 垂直法兰面向外。
    G  工具（夹爪）：原点在试管轴线上、和相机光心同高；Z_G 沿试管轴线指向管尖，X_G 指向相机。
    C  相机（和 robot/ 里一致）：X 向右，Y 向下，Z 沿光轴向前。
    P  试管尖：原点在试管圆底的最低点，三个轴和 G 平行（Z_P 沿试管轴线、从夹爪指向管尖）。
    T  码：原点在码中心，X 向右、Y 向上（按码正着看），Z 垂直码面向外（码平贴在架子顶面，所以 Z_T 朝上）。
    H  孔（和 robot/tube_insert.py 的约定一致）：原点在孔口中心、架子顶面上，Z 沿孔轴指向孔里面（朝下，
       也就是下插方向）；X_H = X_T，Y_H = -Y_T。
    对准的意思：P 的原点落在 H 的 Z 轴上，并且 Z_P 和 Z_H 同向。

固定变换在哪里取
    T_E_C  相机在末端里：本文件 T_E_C（仿真里相机就是按它装的，没有加标定误差）
    T_E_P  试管尖在末端里：本文件 T_E_P（试管固定在夹爪上，不是靠摩擦夹住）
    T_C_P  试管尖在相机里：本文件 T_C_P（robot/ 接口的 tube_in_cam）
    T_T_H  孔在码里：本文件 hole_in_tag(row, col)（架子图纸）
    相机内参：本文件 K
"""
import numpy as np

# ---------- 机械臂：一台 7 轴机械臂 ----------
# 运动学参数取自一台实际 7 轴机械臂的参数。
# 每行 [alpha 度, a 毫米, d 毫米, theta 度]：T_i = RotX(alpha)·Trans(a,0,0)·RotZ(theta + q_i)·Trans(0,0,d)
# 第 8 行没有关节，是第 7 轴到法兰面（末端 E）。基座固定。
ARM_NAME = "7 轴机械臂"
DH = [[0.0, 0.0, 158.6, 0.0], [90.0, 0.0, 0.0, 0.0], [-90.0, 0.0, 264.0, 0.0], [90.0, 18.0, 0.0, 180.0],
      [90.0, 18.0, 264.0, 180.0], [90.0, 0.0, 0.0, 90.0], [90.0, 0.0, 0.0, 90.0], [90.0, 0.0, 87.0, 90.0]]
N_JOINTS = 7
JOINT_NAMES = [f"joint_{i + 1}" for i in range(N_JOINTS)]
# 关节限位和速度上限取自同一台实际 7 轴机械臂的参数（只读本机文件，没有连设备）：限位单位是度，速度上限 180 度/秒。
# 真机还有一条“关节 6、7 互相干涉”的边界，这里没有做。
Q_MIN = np.radians([-173.0, -120.0, -173.0, -145.0, -173.0, -60.0, -90.0])
Q_MAX = np.radians([173.0, 120.0, 173.0, 45.0, 173.0, 60.0, 90.0])
JOINT_VEL_LIMIT = np.pi        # 弧度/秒（180 度/秒）
JOINT_DAMPING = 500.0          # 牛·米·秒/弧度。关节是速度驱动：力矩 = 阻尼 ×（目标速度 - 实际速度），刚度为 0。自己定的，不是真机值
JOINT_MAX_TORQUE = 60.0        # 牛·米，驱动力矩上限（自己定的，不是真机值）
LINK_MASS = 1.0                # 千克，每节连杆（占位值，不是真机质量）

# ---------- 试管和夹爪 ----------
TUBE_DIAMETER = 0.013          # 13×100 毫米圆底试管（常见的采血管/小试管规格）
TUBE_LENGTH = 0.100
TUBE_RADIUS = TUBE_DIAMETER / 2
TUBE_MASS = 0.010
TUBE_TOP_IN_G = 0.070          # 试管顶端到工具系原点的距离（沿试管轴线）
GRIP_LENGTH = 0.025            # 夹爪夹住试管最上面这一段


def _T(R=None, t=(0, 0, 0)):
    m = np.eye(4)
    if R is not None:
        m[:3, :3] = R
    m[:3, 3] = t
    return m


def rot_z(rad):
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


# 工具系 G（夹爪）：原点在试管轴线上、和相机光心同高，Z_G 沿试管轴线指向管尖，X_G 指向相机。
# 试管垂直于法兰轴装（Z_G = -Y_E，X_G = Z_E）：真机关节 6 只有 ±60 度，试管沿法兰轴朝下时离限位只有几度；
# 这样装在整个工作范围内离限位最少还有 17 度（搜索过 5 种朝向 × 4 种转角）。
T_E_G = _T(np.column_stack([[0, 0, 1.0], [-1.0, 0, 0], [0, -1.0, 0]]), (0.0, 0.0, 0.030))
T_G_P = _T(t=(0.0, 0.0, TUBE_TOP_IN_G + TUBE_LENGTH))     # 试管尖：沿试管轴线离 G 原点 0.170 米
T_G_C = _T(t=(0.065, 0.0, 0.0))                            # 相机光心偏开试管轴线 65 毫米，光轴和试管平行
T_E_P = T_E_G @ T_G_P                                      # 试管尖在末端里（试管固定在夹爪上，不是靠摩擦夹住）
T_E_C = T_E_G @ T_G_C                                      # 相机在末端里（手眼关系；仿真里没有加标定误差）
T_C_P = np.linalg.inv(T_G_C) @ T_G_P                       # 试管尖在相机里：robot/ 接口的 tube_in_cam

# ---------- 相机（和阶段 2、3 同一组内参） ----------
IMG_W, IMG_H = 640, 480
FOCAL_PX = 500.0
# 主点取 (W-1)/2、(H-1)/2：OpenCV 里像素 (0,0) 指第一个像素的中心，所以画面正中间是 319.5、239.5。
# （一开始写成了 320、240，检测出来的角点整体偏了 -0.5 像素，是从角点像素误差里看出来改掉的。）
CX, CY = (IMG_W - 1) / 2, (IMG_H - 1) / 2
K = np.array([[FOCAL_PX, 0, CX], [0, FOCAL_PX, CY], [0, 0, 1.0]])
DIST = np.zeros(5)             # 仿真相机没有畸变

# ---------- 码 ----------
TAG_FAMILY = "DICT_APRILTAG_36h11"     # cv2.aruco 里的名字
TAG_ID = 0
TAG_SIZE = 0.036               # 黑框外沿的边长
TAG_CELLS = 8                  # 36h11：6×6 数据格 + 一圈黑框
TAG_QUIET_CELLS = 1            # 贴图四周留一格白边
TAG_PATCH = TAG_SIZE * (TAG_CELLS + 2 * TAG_QUIET_CELLS) / TAG_CELLS    # 整张贴纸边长 0.045
TAG_LIFT = 0.0003              # 贴纸比架子顶面高 0.3 毫米（免得两个面重叠渲染发花）；检测时当成 0

# ---------- 试管架（全部写在码坐标系 T 里，Z_T = 0 是架子顶面） ----------
HOLE_DIAMETER = 0.015          # 孔径 15 毫米；和 13 毫米试管的间隙：直径 2 毫米，单边 1 毫米
HOLE_RADIUS = HOLE_DIAMETER / 2
HOLE_PITCH = 0.020
HOLE_ROWS, HOLE_COLS = 3, 4
HOLE_X0 = 0.045                # 第 0 列孔中心的 X_T
RACK_HEIGHT = 0.070            # 顶面离桌面
RACK_TOP_THICK = 0.003         # 顶板厚
RACK_MID_Z = (0.030, 0.033)    # 中间隔板（离桌面的高度范围），同样打孔
RACK_BASE_THICK = 0.005        # 底板，不打孔，试管底落在它上面
RACK_X = (-0.0275, 0.1175)     # 顶板在 X_T 方向的范围
RACK_Y = (-0.0325, 0.0325)
RACK_CENTER_T = np.array([0.045, 0.0, 0.0])    # 架子的几何中心（偏差里的转角绕它转）
HOLE_SEGMENTS = 48             # 孔壁用 48 边形，取外切（边到圆心的距离 = 孔半径），所以间隙不会比上面写的小
TARGET_HOLE = (1, 1)           # 默认要插的孔（行，列）
SEAT_DEPTH = RACK_HEIGHT - RACK_BASE_THICK     # 试管尖从顶面往下走 65 毫米落到底板
INSERT_DEPTH = 0.060           # 打算让算法插到的深度：离底板还有 5 毫米，不去顶底板
HOVER_HEIGHT = 0.020           # 对准时管尖在孔口上方的高度（robot/tube_insert.py 的默认值）
# 第二步传给 robot/tube_insert.py 的 InsertParams 的参数（协调人转来的鲁班的数值；没列的用算法默认值）
INSERT_PARAMS = dict(insert_depth=INSERT_DEPTH, hover_height=HOVER_HEIGHT, align_lat_tol=0.0005, align_tilt_tol=float(np.radians(0.5)),
                     insert_lat_pause=0.0006, insert_lat_abort=0.0008, insert_blind_time_max=10.0)


def hole_in_tag(row=TARGET_HOLE[0], col=TARGET_HOLE[1]):
    """T_T_H：孔在码坐标系里的位姿（图纸值）。"""
    return _T(np.diag([1.0, -1.0, -1.0]), (HOLE_X0 + HOLE_PITCH * col, HOLE_PITCH * (row - (HOLE_ROWS - 1) / 2), 0.0))


# ---------- 示教位置（架子没被挪动时的位置） ----------
HOLE_W_NOMINAL = np.array([0.410, 0.0, RACK_HEIGHT])       # 目标孔中心在世界里的示教位置
R_W_T_NOMINAL = rot_z(np.pi)                               # 码的 X 朝机械臂这边（孔在码和机械臂之间）
T_W_T_NOMINAL = _T(R_W_T_NOMINAL, HOLE_W_NOMINAL - R_W_T_NOMINAL @ hole_in_tag()[:3, 3])
R_W_G_DOWN = np.diag([1.0, -1.0, -1.0])                    # 试管竖直朝下：X_G = X_W，Z_G = -Z_W
OFFSET_XY = 0.03               # 架子水平偏差范围 ±3 厘米
OFFSET_YAW = np.radians(10.0)  # 绕竖直轴 ±10 度


def rack_pose(dx=0.0, dy=0.0, yaw=0.0):
    """架子被挪动后码在世界里的位姿 T_W_T：先绕架子几何中心的竖直轴转 yaw，再平移 (dx, dy)。只给仿真摆场景和评分用。"""
    turn = _T(t=RACK_CENTER_T) @ _T(rot_z(yaw)) @ _T(t=-RACK_CENTER_T)
    return _T(t=(dx, dy, 0.0)) @ T_W_T_NOMINAL @ turn


def end_pose_over(hole_w, cam_height, yaw=0.0):
    """试管竖直朝下、轴线对着 hole_w（世界坐标的孔口中心）、相机离架子顶面 cam_height 时的 T_W_E。
    试管尖离顶面的高度 = cam_height - 0.170（负数表示已经插进去这么深）。"""
    T_W_G = _T(rot_z(yaw) @ R_W_G_DOWN, [hole_w[0], hole_w[1], hole_w[2] + cam_height])
    return T_W_G @ np.linalg.inv(T_E_G)


CAM_ABOVE_TIP = T_G_P[2, 3] - T_G_C[2, 3]      # 相机比试管尖高 0.170 米

# ---------- 仿真步长 ----------
PHYSICS_DT = 1.0 / 200.0
CONTROL_DT = 0.02              # 控制和出图 50 赫兹，和阶段 2、3 的步长一样
SUBSTEPS = round(CONTROL_DT / PHYSICS_DT)


# ---------- 第二步：闭环 ----------
# 渲染画面比同一时刻读到的关节角晚多少帧。measure_lag.py 单独复测的结论：渲染是异步的，晚几帧取决于两次 step 之间
# 实际隔了多久——隔 20 毫秒以上固定晚 1 帧；只隔十几毫秒时有的帧晚 1 帧、有的晚 2 帧，平均值随机器快慢在 1.2~2.1 之间变。
# 所以现在闭环里每次 step 之前至少等 RENDER_MIN_GAP 秒，滞后就固定是 1 帧。
# 以前（到算法 64fce3e 那一轮为止）没有这个等待，用的是第一步量出来的平均值 1.5 帧；和那一轮逐次对比的旧种子批次仍按旧办法跑。
IMAGE_LAG_FRAMES = 1.0
RENDER_MIN_GAP = 0.025
IMAGE_LAG_FRAMES_LEGACY = 1.5  # 旧办法：不等待，按 1.5 帧在前后两帧之间插值
START_CAM_HEIGHT = 0.26        # 每次试验的起点：示教位置上方，相机离架子顶面 0.26 米（管尖在孔口上方 9 厘米）

# 成功判据，第 2 版（全部按仿真真值评，不按检测值、也不按控制器自己报的状态；在跑这一版的正式试验之前定下来并提交）。
# 第 1 版（提交 9569bf4）只有前 5 条；协调人转来鲁班的发现“测量有固定倾角偏差时算法会带着歪角插到底并报 done”之后，
# 加了“管壁余量”和“持续接触”两条，并把结果分成四类。第 1 版下跑的那一批（种子 20261229）保留作记录，第 2 版换种子全部重跑。
SUCCESS = dict(
    status="done",                 # 控制器自己报告插到位（只是必要条件）
    depth_min=INSERT_DEPTH - 0.002,   # 停稳后管尖真实进孔深度在 58 ~ 62 毫米
    depth_max=INSERT_DEPTH + 0.002,
    tilt_max=float(np.radians(1.0)),  # 停稳后管轴和孔轴的真实夹角不超过 1 度
    force_max=10.0,                # 全程试管上的接触力没有连续 force_frames 帧超过 10 牛（仿真这边独立的门槛，不停机，只判不合格）
    force_frames=2,
    time_max=60.0,                 # 从起点到控制器报告结束不超过 60 秒
    clearance_min=-0.00005,        # 全程管壁到孔壁的最小余量（几何算，见 wall_clearance）不低于 -0.05 毫米（物理仿真里碰上时余量是 0 上下，留一点数值误差）
    sustained_frames=5,            # “持续接触”：接触力 ≥ CONTACT_TOUCH 连续 5 帧（0.1 秒）及以上。有持续接触不算成功
)
# 依据：深度 ±2 毫米——检测的深度偏差在悬停高度约 0.8 毫米，离底板还要留 3 毫米；倾角 1 度——两层板相隔约 37 毫米，1 度就是 0.65 毫米横移；
# 10 牛——第一步里顶住孔沿或板面第一帧就有 12 ~ 20 牛，被圆底导进孔（偏 1.5 ~ 3 毫米）是 2.4 ~ 7.5 牛；
# 持续接触 0.1 秒——擦一下（一两帧）和一路蹭着孔壁下去要分开。
# 每次试验归到下面四类之一，分别计数；**只有前两类算成功**：
#   clean           没有接触的成功：报 done，各条都满足，全程接触力不到 CONTACT_TOUCH
#   brief_contact   有短暂接触的成功：报 done，各条都满足，有过接触但不到“持续接触”
#   done_but_bad    报 done 但真值不合格：深度、倾角、余量、持续接触、力超门槛、超时里有任何一条不满足
#   failed          控制器自己报 failed（或到时限还没结束）
# 另外单独数一个数方便按宽一点的标准算：“深度到位、有接触、力没超门槛”（不管接触是不是持续的）。
CONTACT_TOUCH = 0.2            # 牛
PLATE_DEPTHS = (0.0, RACK_TOP_THICK, RACK_HEIGHT - RACK_MID_Z[1], RACK_HEIGHT - RACK_MID_Z[0])   # 顶板和隔板的上下表面在孔口以下多深：0、3、37、40 毫米


def wall_clearance(T_H_P):
    """管壁到孔壁的最小余量（米）：在顶板、隔板的上下表面这 4 个深度上，孔半径 -（管轴离孔心的距离 + 试管在这个截面上的半径）。
    正数 = 没碰上，0 = 正好贴上，负数 = 几何上已经嵌进去了。板子所在深度上还没有试管（管尖还没到）时不算，返回 inf。
    T_H_P：管尖在孔系里的真实位姿。纯几何，和接触力是两个独立的量，可以互相核对。"""
    p, a = T_H_P[:3, 3], T_H_P[:3, 2]
    best = np.inf
    for z in PLATE_DEPTHS:
        if abs(a[2]) < 1e-6:
            continue
        back = (p[2] - z) / a[2]                     # 这个深度的截面离管尖多远（沿管轴往回量）
        if back < 0 or back > TUBE_LENGTH:
            continue
        m = p[:2] - back * a[:2]
        radius = TUBE_RADIUS / max(a[2], 0.1) if back >= TUBE_RADIUS else np.sqrt(TUBE_RADIUS ** 2 - (TUBE_RADIUS - back) ** 2)
        best = min(best, HOLE_RADIUS - (float(np.hypot(m[0], m[1])) + radius))
    return best


def Rt(T):
    """4×4 -> (R, t)，robot/ 里的接口用这种写法。"""
    return T[:3, :3].copy(), T[:3, 3].copy()
