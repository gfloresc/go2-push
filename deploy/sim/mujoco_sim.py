"""Headless real-time Go2 simulator in MuJoCo that speaks unitree_sdk2 DDS like the robot.

Uses Unitree's model (unitree_mujoco/unitree_robots/go2/go2.xml), a different simulator and model
from training. Unlike unitree_mujoco's bridge, the PD from LowCmd is evaluated every physics step
(as the motor drivers do) instead of once per received command. Optionally adds a box, records a
follow-camera video, logs the ground truth and sends the robot and box poses as a motion capture
system would (``go2_deploy/mocap.py``). The box geom has the highest priority, so its friction is
the one used against the floor and the robot.

    MUJOCO_GL=egl python sim/mujoco_sim.py --duration 60 --video out.mp4 --log truth.npz
"""

import argparse
import os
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
  </asset>
  <worldbody>
    <light pos="0 0 4" dir="0.2 0.3 -1" directional="true" diffuse="0.5 0.5 0.5" castshadow="false"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="grid"/>
    {extra}
  </worldbody>
</mujoco>"""

BOX = """<body name="box" pos="{x} {y} {z}" euler="0 0 {yaw}"><freejoint/>
      <geom name="box" type="box" size="{hx} {hy} {hz}" mass="{m}" friction="{mu} 0.005 0.0001" priority="2" condim="3" rgba="0.80 0.69 0.52 1"/>
    </body>
    <geom name="goal" type="box" size="{hx} {hy} 0.003" pos="{gx} {gy} 0.003" euler="0 0 {gyaw}"
      contype="0" conaffinity="0" rgba="0.2 0.75 0.5 0.6"/>"""


class Sim:
    def __init__(self, args):
        extra = ""
        if args.box:
            dx, dy, dz, m = args.box
            gx, gy, gyaw = args.goal
            extra = BOX.format(x=args.box_xy[0], y=args.box_xy[1], yaw=args.box_yaw, z=dz / 2 + 0.002, hx=dx / 2, hy=dy / 2,
                               hz=dz / 2, m=m, mu=args.box_friction, gx=gx, gy=gy, gyaw=gyaw)
        path = os.path.join(GO2_DIR, "_deploy_scene.xml")
        with open(path, "w") as f:
            f.write(SCENE.format(extra=extra))
        self.m = mujoco.MjModel.from_xml_path(path)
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
        self.d.qpos[:3], self.d.qpos[3:7] = [0, 0, 0.12], [1, 0, 0, 0]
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
    p.add_argument("--box_friction", type=float, default=0.5)
    p.add_argument("--goal", type=float, nargs=3, default=(2.5, 0.5, 0.0), metavar=("X", "Y", "YAW"))
    p.add_argument("--splayed", action="store_true", help="start lying with the legs splayed (real robot after release)")
    p.add_argument("--motor_temp", type=float, default=35.0, help="initial motor temperature [C]")
    p.add_argument("--video", type=str, default=None)
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--camera", type=float, nargs=3, default=(-135.0, -22.0, 2.4), metavar=("AZIMUTH", "ELEVATION", "DISTANCE"))
    p.add_argument("--log", type=str, default=None)
    p.add_argument("--stop_on_damp", action="store_true", help="end when the controller switches to damping")
    p.add_argument("--mocap_port", type=int, default=None, help="send robot/box poses at 50 Hz to localhost")
    args = p.parse_args()

    ChannelFactoryInitialize(1, "lo")
    sim = Sim(args)
    renderer = cam = None
    frames = []
    if args.video:
        renderer = mujoco.Renderer(sim.m, 720, 1280)
        cam = mujoco.MjvCamera()
        cam.type, cam.distance, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_FREE, args.camera[2], args.camera[0], args.camera[1]
        cam.lookat[:] = sim.d.qpos[:3]
    log = []
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if args.mocap_port else None
    n_steps, render_every = int(args.duration / args.dt), max(1, round(1.0 / (args.fps * args.dt)))
    t0 = time.monotonic()
    late = 0
    print("[SIM] running", flush=True)
    active = False
    for k in range(n_steps):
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
        if renderer is not None and k % render_every == 0:
            target = sim.d.qpos[:3].copy()
            if sim.box_id >= 0:
                target = 0.5 * (target + np.array([args.goal[0], args.goal[1], 0.2]))
            cam.lookat[:] = 0.9 * cam.lookat + 0.1 * target if k else target
            cam.lookat[2] = 0.2
            renderer.update_scene(sim.d, cam)
            frames.append(renderer.render().copy())
        wait = t0 + (k + 1) * args.dt - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        elif wait < -0.02:
            late += 1
    print(f"[SIM] done, {late} steps more than 20 ms behind real time", flush=True)
    if args.log:
        np.save(args.log, np.array(log))
    if frames:
        import imageio.v2 as imageio

        imageio.mimwrite(args.video, frames, fps=args.fps, codec="libx264", quality=8, macro_block_size=8)
        print(f"[SIM] video {args.video} ({len(frames)} frames)", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
