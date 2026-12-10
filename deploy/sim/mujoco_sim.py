"""Headless real-time Go2 simulator in MuJoCo that speaks unitree_sdk2 DDS like the robot.

Uses Unitree's model (unitree_mujoco/unitree_robots/go2/go2.xml), a different simulator and model
from training. Unlike unitree_mujoco's bridge, the PD from LowCmd is evaluated every physics step
(as the motor drivers do) instead of once per received command. Optionally adds a box, records a
follow-camera video, logs the ground truth and sends the robot and box poses as a motion capture
system would (``go2_deploy/mocap.py``). The box geom has the highest priority, so its friction is
the one used against the floor and the robot.

``--tags PORT`` adds the printed AprilTags (box lid, ``--floor_tag`` on the floor) and the RealSense RGB camera on the
trunk (1280x720, ``go2_deploy.tags`` pose and assumed intrinsics); every 0.1 s it renders that camera, runs the same
detector as the Jetson and sends the detections to PORT (``go2_deploy.tag_link``). The video then shows the camera
view with the detections in a corner.

    MUJOCO_GL=egl python sim/mujoco_sim.py --duration 60 --video out.mp4 --log truth.npz
"""

import argparse
import json
import math
import os
import queue
import signal
import socket
import sys
import threading
import time

import mujoco
import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowState_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from go2_deploy import mocap  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAG_PNG = os.path.join(REPO, "docs", "apriltags", "tag36h11_id{:05d}.png")
CAM_W, CAM_H, CAM_F = 1280, 720, 920.0  # RealSense RGB, assumed intrinsics (as go2_deploy/test_tags_synthetic.py)

GO2_DIR = os.path.expanduser("~/unitree/unitree_mujoco/unitree_robots/go2")
LYING = [0.0, 1.36, -2.65] * 4  # SDK order, joints folded, belly on the ground
# real robot after releasing sport mode (passive damping lets the legs splay), 2026-11-05
SPLAYED = [-0.59, 0.81, -2.41, 0.78, 0.38, -2.06, -0.73, 0.94, -2.49, 0.68, 0.98, -2.52]

SCENE = """<mujoco model="go2 deploy scene">
  <include file="go2.xml"/>
  <visual>
    <global offwidth="1280" offheight="720" azimuth="-130" elevation="-20"/>
    <headlight diffuse="0.45 0.45 0.45" ambient="0.3 0.3 0.3" specular="0 0 0"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.86 0.88 0.90" rgb2="0.62 0.66 0.70" width="512" height="3072"/>
    <texture type="2d" name="grid" builtin="checker" mark="edge" rgb1="0.80 0.80 0.79" rgb2="0.70 0.70 0.69"
      markrgb="0.55 0.55 0.55" width="300" height="300"/>
    <material name="grid" texture="grid" texuniform="true" texrepeat="2 2" reflectance="0.0"/>
    {assets}
  </asset>
  <worldbody>
    <light pos="0 0 4" dir="0.2 0.3 -1" directional="true" diffuse="0.5 0.5 0.5" castshadow="false"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="grid"/>
    {extra}
  </worldbody>
</mujoco>"""

BOX = """<body name="box" pos="{x} {y} {z}" euler="0 0 {yaw}"><freejoint/>
      <geom name="box" type="box" size="{hx} {hy} {hz}" mass="{m}" friction="{mu} 0.005 0.0001" priority="2" condim="3" rgba="0.80 0.69 0.52 1"/>
      {lid}
    </body>
    <geom name="goal" type="box" size="{hx} {hy} 0.003" pos="{gx} {gy} 0.003" euler="0 0 {gyaw}"
      contype="0" conaffinity="0" rgba="0.2 0.75 0.5 0.6"/>"""


TAG_YAW_OFFSET = -np.pi / 2  # texture up is +y of the plate; the tag +y (caption side) goes along the yaw


def tag_texture(i, side, path):
    """PNG of tag ``i``: its black square plus a 2 cm white margin, as cut from the printed sheet. Returns half size."""
    import cv2

    img = cv2.imread(TAG_PNG.format(i), cv2.IMREAD_GRAYSCALE)
    ys, xs = np.where(img < 128)
    x0, x1, y0 = xs.min(), xs.max() + 1, ys.min()
    sq = cv2.resize(img[y0:y0 + (x1 - x0), x0:x1], (480, 480), interpolation=cv2.INTER_NEAREST)
    margin = 0.02 if side > 0.1 else 0.01  # white margin as cut: 2 cm, 1 cm for the 8 cm corner tags
    pad = round(480 * margin / side)
    cv2.imwrite(path, cv2.cvtColor(cv2.copyMakeBorder(sq, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255), cv2.COLOR_GRAY2BGR))
    return side / 2 + margin


def tag_assets(ids):
    from go2_deploy.tags import TAG_SIZE

    out, half = [], {}
    os.makedirs(os.path.join(GO2_DIR, "_tags"), exist_ok=True)
    for i in ids:
        path = os.path.join(GO2_DIR, "_tags", f"tag{i}.png")
        half[i] = tag_texture(i, TAG_SIZE[i], path)
        out.append(f'<texture name="tag{i}" type="2d" file="{path}"/><material name="tag{i}" texture="tag{i}" '
                   f'texrepeat="1 1" specular="0" shininess="0" reflectance="0"/>')
    return "\n    ".join(out), half


def tag_geom(i, half, x, y, z, yaw_deg):
    """Tag plate; the Unitree model compiles angles in radians."""
    # a thin plate, not a plane (planes are only allowed in static bodies); no mass, no contacts
    return (f'<geom type="box" size="{half} {half} 0.0005" pos="{x} {y} {z}" euler="0 0 {np.radians(yaw_deg) + TAG_YAW_OFFSET}" '
            f'material="tag{i}" contype="0" conaffinity="0" mass="0" group="1"/>')


def wall_tag_geom(i, half, x, y, face_deg):
    """Upright tag plate standing on the floor (bottom edge on it), its face toward ``face_deg``, caption side up."""
    a = np.radians(face_deg)
    return (f'<geom type="box" size="{half} {half} 0.0005" pos="{x} {y} {half + 0.001}" '
            f'xyaxes="{-np.sin(a)} {np.cos(a)} 0 0 0 1" material="tag{i}" contype="0" conaffinity="0" mass="0" group="1"/>')


class Sim:
    def __init__(self, args):
        extra, assets = "", ""
        lid_tags = None
        if args.tags is not None:
            from go2_deploy.tags import lid_tags as _lid_tags

            lid_tags = _lid_tags(args.box[:3], args.lid) if args.box else None
            ids = sorted({*(t[0] for t in args.floor_tag + args.wall_tag), *(lid_tags or {})})
            assets, half = tag_assets([int(i) for i in ids])
            for i, x, y, yaw in args.floor_tag:
                extra += tag_geom(int(i), half[int(i)], x, y, 0.0006, yaw) + "\n    "
            for i, x, y, face in args.wall_tag:
                extra += wall_tag_geom(int(i), half[int(i)], x, y, face) + "\n    "
        if args.box:
            dx, dy, dz, m = args.box
            gx, gy, gyaw = args.goal
            lid = "\n      ".join(tag_geom(i, half[i], ox, oy, dz / 2 + 0.0006, 0.0) for i, (ox, oy) in (lid_tags or {}).items())
            extra += BOX.format(x=args.box_xy[0], y=args.box_xy[1], yaw=args.box_yaw, z=dz / 2 + 0.002, hx=dx / 2, hy=dy / 2,
                                hz=dz / 2, m=m, mu=args.box_friction, gx=gx, gy=gy, gyaw=gyaw, lid=lid)
        path = os.path.join(GO2_DIR, "_deploy_scene.xml")
        with open(path, "w") as f:
            f.write(SCENE.format(extra=extra, assets=assets))
        spec = mujoco.MjSpec.from_file(path)
        if args.tags is not None:
            from go2_deploy.tags import CAM_POS_B, CAM_TILT, camera_to_body

            # MuJoCo cameras look along -z with +y up: optical (x right, y down, z forward) -> diag(1, -1, -1)
            q = np.zeros(4)
            tilt = CAM_TILT if args.cam_tilt is None else np.radians(args.cam_tilt)
            mujoco.mju_mat2Quat(q, (camera_to_body(tilt) @ np.diag([1.0, -1.0, -1.0])).ravel())
            spec.body("base_link").add_camera(name="realsense", pos=CAM_POS_B.tolist(), quat=q.tolist(),
                                              fovy=float(np.degrees(2 * np.arctan(CAM_H / 2 / CAM_F))))
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.m.opt.timestep = args.dt
        if args.foot_friction is not None:
            for name in ("FL", "FR", "RL", "RR"):
                for g in range(self.m.ngeom):
                    if self.m.geom_bodyid[g] == self.m.body(f"{name}_calf").id and self.m.geom_priority[g] > 0:
                        self.m.geom_friction[g, 0] = args.foot_friction
        if args.foot_condim is not None:
            for g in range(self.m.ngeom):
                if self.m.geom_priority[g] == 1:  # the four feet (the box has priority 2)
                    self.m.geom_condim[g] = args.foot_condim
        if args.joint_frictionloss is not None:
            self.m.dof_frictionloss[6:] = args.joint_frictionloss
        # start lying on the ground, facing +x
        rx, ry, ryaw = args.robot_pose
        self.d.qpos[:3], self.d.qpos[3:7] = [rx, ry, 0.12], [math.cos(math.radians(ryaw) / 2), 0, 0, math.sin(math.radians(ryaw) / 2)]
        self.jq = [self.m.jnt_qposadr[self.m.actuator_trnid[i, 0]] for i in range(12)]
        self.jv = [self.m.jnt_dofadr[self.m.actuator_trnid[i, 0]] for i in range(12)]
        self.d.qpos[self.jq] = SPLAYED if args.splayed else LYING
        # foot geoms in LowState.foot_force order (FR, FL, RR, RL)
        self.foot_geoms = [next(g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == self.m.body(f"{n}_calf").id and self.m.geom_priority[g] == 1)
                           for n in ("FR", "FL", "RR", "RL")]
        self.temp0 = args.motor_temp
        self.temp = np.full(12, float(args.motor_temp))
        mujoco.mj_forward(self.m, self.d)
        self.box_id = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "box") if args.box else -1

        self.lock = threading.Lock()
        self.cmd = None
        self.state = unitree_go_msg_dds__LowState_()
        self.pub = ChannelPublisher("rt/lowstate", LowState_)
        self.pub.Init()
        self.sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
        self.sub.Init(self._on_cmd, 10)

    def _on_cmd(self, msg):
        kp = np.array([msg.motor_cmd[i].kp for i in range(12)])
        kd = np.array([msg.motor_cmd[i].kd for i in range(12)])
        q = np.array([msg.motor_cmd[i].q for i in range(12)])
        q = np.where(kp > 0, q, 0.0)  # PosStopF with kp = 0
        dq = np.array([msg.motor_cmd[i].dq for i in range(12)])
        dq = np.where(np.abs(dq) > 1e3, 0.0, dq)
        tau = np.array([msg.motor_cmd[i].tau for i in range(12)])
        with self.lock:
            self.cmd = (kp, kd, q, dq, tau)

    def step(self):
        q, dq = self.d.qpos[self.jq], self.d.qvel[self.jv]
        with self.lock:
            cmd = self.cmd
        if cmd is None:
            self.d.ctrl[:] = 0.0
        else:
            kp, kd, q_des, dq_des, tau = cmd
            self.d.ctrl[:] = tau + kp * (q_des - q) + kd * (dq_des - dq)  # clipped to ctrlrange by MuJoCo
        mujoco.mj_step(self.m, self.d)
        # crude motor heating: dT/dt = k tau^2 - (T - T0) / tc, fitted to the real robot (2026-11-05: ~9 N m held
        # for ~400 s took the front hips from ~35 to ~80 C)
        tau_m = self.d.actuator_force[:12]
        self.temp += self.m.opt.timestep * (0.0019 * tau_m**2 - (self.temp - self.temp0) / 600.0)
        s = self.state
        for i in range(12):
            s.motor_state[i].q = float(self.d.qpos[self.jq[i]])
            s.motor_state[i].dq = float(self.d.qvel[self.jv[i]])
            s.motor_state[i].tau_est = float(self.d.actuator_force[i])
            s.motor_state[i].temperature = int(self.temp[i])
        s.power_v = 31.0
        force = np.zeros(6)
        s.foot_force = [0, 0, 0, 0]
        for c in range(self.d.ncon):
            con = self.d.contact[c]
            for leg, g in enumerate(self.foot_geoms):
                if g in (con.geom1, con.geom2):
                    mujoco.mj_contactForce(self.m, self.d, c, force)
                    s.foot_force[leg] += int(abs(force[0]))
        s.imu_state.quaternion = [float(v) for v in self.d.sensor("imu_quat").data]
        s.imu_state.gyroscope = [float(v) for v in self.d.sensor("imu_gyro").data]
        s.imu_state.accelerometer = [float(v) for v in self.d.sensor("imu_acc").data]
        s.tick += 1
        self.pub.Write(s)


def detect_loop(frames_q, port, view):
    """Camera side, as on the Jetson: detect the tags in each frame and send them (``go2_deploy.tag_link``)."""
    import cv2

    from go2_deploy import tag_link
    from go2_deploy.tags import TagDetector

    det = TagDetector(np.array([[CAM_F, 0.0, CAM_W / 2], [0.0, CAM_F, CAM_H / 2], [0.0, 0.0, 1.0]]))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    while True:
        t, rgb = frames_q.get()
        tags = det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        tag_link.send(sock, ("127.0.0.1", port), t, tags)
        img = rgb.copy()
        for tg in tags:
            c = tg.corners.astype(np.int32)
            cv2.polylines(img, [c], True, (40, 200, 90), 4)
            cv2.putText(img, f"ID {tg.id}", tuple(c[0] + np.array([0, -12])), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (40, 200, 90), 3)
        view["img"] = cv2.resize(img, (448, 252), interpolation=cv2.INTER_AREA)


INSET_LEFT = os.environ.get("INSET_LEFT") == "1"  # camera view in the top left corner (keeps the robot clear)


def inset(img, small):
    """Camera view with its detections in the top right (or left) corner of a video frame."""
    import cv2

    img = img.copy()
    h, w = small.shape[:2]
    x0, y0 = (16 if INSET_LEFT else img.shape[1] - w - 16), 16
    img[y0 - 3:y0 + h + 3, x0 - 3:x0 + w + 3] = 255
    img[y0:y0 + h, x0:x0 + w] = small
    if not INSET_LEFT:  # left inset: the caller labels it
        cv2.putText(img, "RealSense RGB + detector", (x0, y0 + h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (30, 30, 30), 2)
    return img


def mat_to_quat_xyzw(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [x, y, z, w]


class FakeLio:
    """FAST-LIO and lio_bridge.py stand-in: the LiDAR pose in the 'LiDAR at start' frame, and relocalization answers
    with the map <- FAST-LIO world transform of --map_tf (plus --reloc_noise)."""

    def __init__(self, args):
        from go2_deploy.lio_link import mount_transform

        self.R_bl, self.p_bl = mount_transform()
        self.args, self.T0 = args, None
        self.out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.req = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.req.bind(("127.0.0.1", args.lio + 1))
        self.req.setblocking(False)

    def lidar_world(self, qpos):
        w, x, y, z = qpos[3:7]
        R_wb = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        return R_wb @ self.R_bl, R_wb @ self.p_bl + qpos[:3]

    def step(self, qpos, send):
        R, p = self.lidar_world(qpos)
        if self.T0 is None:
            self.T0 = (R, p)
        R0, p0 = self.T0
        if send:
            Rl, pl = R0.T @ R, R0.T @ (p - p0)
            q = mat_to_quat_xyzw(Rl)
            self.out.sendto(json.dumps({"t": time.time(), "p": pl.tolist(), "q": q}).encode(),
                            ("127.0.0.1", self.args.lio))
        try:
            _, who = self.req.recvfrom(64)
        except BlockingIOError:
            return
        mx, my, myaw = self.args.map_tf
        ncm, ndeg = self.args.reloc_noise
        rng = np.random.default_rng()
        mx, my = mx + rng.normal(0, ncm / 100), my + rng.normal(0, ncm / 100)
        a = math.radians(myaw + rng.normal(0, ndeg))
        R_mW = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
        R_mw, p_mw = R_mW @ R0, R_mW @ p0 + np.array([mx, my, 0.0])  # map <- sim world <- FAST-LIO world
        self.req.sendto(json.dumps({"R_mw": R_mw.tolist(), "p_mw": p_mw.tolist(), "score": 0.95, "fake": True}).encode(), who)
        print("[SIM] relocalization answered", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--duration", type=float, default=60.0)
    p.add_argument("--dt", type=float, default=0.005)
    p.add_argument("--foot_friction", type=float, default=None, help="default: Unitree model (0.4)")
    p.add_argument("--foot_condim", type=int, default=None, help="3: no rolling/torsional foot friction (default 6)")
    p.add_argument("--joint_frictionloss", type=float, default=None, help="default: Unitree model (0.2 N m)")
    p.add_argument("--box", type=float, nargs=4, default=None, metavar=("DX", "DY", "DZ", "MASS"))
    p.add_argument("--box_xy", type=float, nargs=2, default=(0.8, 0.0))
    p.add_argument("--box_yaw", type=float, default=0.0)
    p.add_argument("--lid", choices=("center", "corners", "sheet"), default="center", help="lid tags (go2_deploy.tags.lid_tags)")
    p.add_argument("--box_friction", type=float, default=0.5)
    p.add_argument("--goal", type=float, nargs=3, default=(2.5, 0.5, 0.0), metavar=("X", "Y", "YAW"))
    p.add_argument("--robot_pose", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "YAW_DEG"))
    p.add_argument("--lio", type=int, default=None, metavar="PORT",
                   help="fake FAST-LIO: LiDAR pose (world = LiDAR at start) to PORT at 10 Hz, relocalization on PORT + 1")
    p.add_argument("--map_tf", type=float, nargs=3, default=(0.0, 0.0, 0.0), metavar=("X", "Y", "YAW_DEG"),
                   help="room map frame: the sim world seen from it (map <- world, planar)")
    p.add_argument("--reloc_noise", type=float, nargs=2, default=(0.0, 0.0), metavar=("CM", "DEG"))
    p.add_argument("--splayed", action="store_true", help="start lying with the legs splayed (real robot after release)")
    p.add_argument("--motor_temp", type=float, default=35.0, help="initial motor temperature [C]")
    p.add_argument("--video", type=str, default=None)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--camera", type=float, nargs=3, default=(-135.0, -22.0, 2.4), metavar=("AZIMUTH", "ELEVATION", "DISTANCE"))
    p.add_argument("--log", type=str, default=None)
    p.add_argument("--stop_on_damp", action="store_true", help="end when the controller switches to damping")
    p.add_argument("--mocap_port", type=int, default=None, help="send robot/box poses at 50 Hz to localhost")
    p.add_argument("--tags", type=int, default=None, metavar="PORT", help="render the RealSense, detect AprilTags, send to PORT")
    p.add_argument("--floor_tag", type=float, nargs=4, action="append", default=[], metavar=("ID", "X", "Y", "YAW_DEG"),
                   help="floor tag; YAW_DEG is the direction of its caption side (tag +y)")
    p.add_argument("--wall_tag", type=float, nargs=4, action="append", default=[], metavar=("ID", "X", "Y", "FACE_DEG"),
                   help="upright tag standing on the floor, facing FACE_DEG (180: toward a robot behind it on -x)")
    p.add_argument("--cam_tilt", type=float, default=None, help="RealSense tilt [deg] (default go2_deploy.tags.CAM_TILT)")
    args = p.parse_args()

    ChannelFactoryInitialize(1, "lo")
    sim = Sim(args)
    renderer = cam = writer = None
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())  # a killed run still closes its video and log
    if args.video:
        import imageio.v2 as imageio

        writer = imageio.get_writer(args.video, fps=args.fps, codec="libx264", quality=8, macro_block_size=8)
        renderer = mujoco.Renderer(sim.m, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.type, cam.distance, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_FREE, args.camera[2], args.camera[0], args.camera[1]
        cam.lookat[:] = sim.d.qpos[:3]
    cam_renderer, frames_q, view = None, None, {"img": None}
    if args.tags is not None:
        cam_renderer, frames_q = mujoco.Renderer(sim.m, CAM_H, CAM_W), queue.Queue(maxsize=1)
        threading.Thread(target=detect_loop, args=(frames_q, args.tags, view), daemon=True).start()
    log = []
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if args.mocap_port else None
    lio = FakeLio(args) if args.lio else None
    n_steps, render_every = int(args.duration / args.dt), max(1, round(1.0 / (args.fps * args.dt)))
    t0 = time.monotonic()
    late = 0
    print("[SIM] running", flush=True)
    active = False
    for k in range(n_steps):
        if stop.is_set():
            break
        sim.step()
        if args.stop_on_damp and sim.cmd is not None:
            stiff = bool(np.any(sim.cmd[0] > 0))
            if active and not stiff:
                break
            active |= stiff
        if k % 4 == 0:
            d = sim.d
            box = d.xpos[sim.box_id].copy() if sim.box_id >= 0 else np.zeros(3)
            boxq = d.xquat[sim.box_id].copy() if sim.box_id >= 0 else np.zeros(4)
            log.append(np.concatenate([[time.time(), d.time], d.qpos[:7], d.qvel[:6], box, boxq]))
            if udp is not None:
                mocap.send(udp, ("127.0.0.1", args.mocap_port), d.time, d.qpos[:7], np.concatenate([box, boxq]))
            if lio is not None:
                lio.step(d.qpos[:7], k % 20 == 0)
        if cam_renderer is not None and k % round(0.1 / args.dt) == 0:  # RealSense frame for the detector, 10 Hz
            cam_renderer.update_scene(sim.d, camera="realsense")
            frame = (sim.d.time, cam_renderer.render().copy())
            try:
                frames_q.get_nowait()  # the detector is late: drop the old frame, as a camera driver does
            except queue.Empty:
                pass
            frames_q.put(frame)
        if renderer is not None and k % render_every == 0:
            target = sim.d.qpos[:3].copy()
            if sim.box_id >= 0:
                target = 0.5 * (target + np.array([args.goal[0], args.goal[1], 0.2]))
            cam.lookat[:] = 0.9 * cam.lookat + 0.1 * target if k else target
            cam.lookat[2] = 0.2
            renderer.update_scene(sim.d, cam)
            img = renderer.render()  # frame by frame: 75 s of 720p in memory is about 5 GB
            if view["img"] is not None:
                img = inset(img, view["img"])
            writer.append_data(img)
        wait = t0 + (k + 1) * args.dt - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        elif wait < -0.02:
            late += 1
    print(f"[SIM] done, {late} steps more than 20 ms behind real time", flush=True)
    if args.log:
        np.save(args.log, np.array(log))
    if writer is not None:
        writer.close()
        print(f"[SIM] video {args.video}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
