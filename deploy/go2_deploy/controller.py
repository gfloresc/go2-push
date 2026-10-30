"""Low-level Go2 controller over unitree_sdk2 (DDS). The same code drives unitree_mujoco and the robot.

States: PASSIVE (damping) -> STAND (ramp to the default pose) -> POLICY -> DAMP (emergency, latched).
Safety: DAMP when the trunk tilts more than ``max_tilt_deg``, when LowState stops arriving, when the
policy output is not finite, or when, with the nominal posture commanded, a joint stays more than
``max_joint_dev`` rad from the default pose for ``stuck_time`` s (a leg trapped in a split: 1.16 rad
in sim2sim; walking at the nominal posture stays below 0.8 rad, other postures reach 1.15 rad).
"""

import math
import threading
import time

import numpy as np
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC

from . import config as C
from .locomotion import LocomotionPolicy, clip_command, projected_gravity

PASSIVE, STAND, POLICY, DAMP = "PASSIVE", "STAND", "POLICY", "DAMP"
POS_STOP, VEL_STOP = 2.146e9, 16000.0  # "no position/velocity target" in LowCmd


class Go2Controller:
    def __init__(self, policy_path, stand_time=2.5, stand_kp=40.0, stand_kd=1.0, damp_kd=3.0,
                 max_tilt_deg=50.0, state_timeout=0.1, max_joint_dev=1.0, stuck_time=1.5):
        self.policy = LocomotionPolicy(policy_path)
        self.stand_time, self.stand_kp, self.stand_kd, self.damp_kd = stand_time, stand_kp, stand_kd, damp_kd
        self.max_tilt, self.state_timeout = math.radians(max_tilt_deg), state_timeout
        self.max_joint_dev, self.stuck_time, self.dev_since = max_joint_dev, stuck_time, None
        self.crc = CRC()
        self.cmd = unitree_go_msg_dds__LowCmd_()
        self.cmd.head[0], self.cmd.head[1], self.cmd.level_flag = 0xFE, 0xEF, 0xFF
        for m in self.cmd.motor_cmd[:20]:
            m.mode, m.q, m.dq, m.kp, m.kd, m.tau = 0x01, POS_STOP, VEL_STOP, 0.0, 0.0, 0.0
        self.state, self.state_t = None, 0.0
        self.lock = threading.Lock()
        self.mode, self.mode_t0, self.q_stand0 = PASSIVE, 0.0, None
        self.command = np.array([0.0, 0.0, 0.0, C.NOMINAL_HEIGHT, 0.0])
        self.reason = ""
        self.log = []

    def start(self):
        self.pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.pub.Init()
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._on_state, 10)

    def _on_state(self, msg):
        with self.lock:
            self.state, self.state_t = msg, time.monotonic()

    def wait_for_state(self, timeout=10.0):
        t0 = time.monotonic()
        while self.state is None:
            if time.monotonic() - t0 > timeout:
                raise TimeoutError("no rt/lowstate received: check the interface and DDS domain")
            time.sleep(0.01)

    # -- state machine ---------------------------------------------------------------------------

    def set_mode(self, mode, reason=""):
        if self.mode == DAMP and mode != DAMP:
            return  # emergency is latched
        if mode != self.mode:
            print(f"[CTRL] {self.mode} -> {mode} {reason}", flush=True)
        if mode == STAND:
            self.q_stand0 = self._read()[2].copy()
        if mode == POLICY:
            self.policy.reset()
        self.mode, self.mode_t0, self.reason = mode, time.monotonic(), reason

    def set_command(self, cmd):
        self.command = clip_command(cmd)

    def _read(self):
        with self.lock:
            s, age = self.state, time.monotonic() - self.state_t
        q = np.array([s.motor_state[i].q for i in range(12)])
        dq = np.array([s.motor_state[i].dq for i in range(12)])
        return s, age, q, dq, np.array(s.imu_state.gyroscope), np.array(s.imu_state.quaternion)

    def step(self):
        """One 20 ms control step: read the state, compute the joint targets, publish LowCmd."""
        s, age, q, dq, gyro, quat = self._read()
        g = projected_gravity(quat)
        tilt = math.acos(min(max(-g[2], -1.0), 1.0))
        if self.mode in (STAND, POLICY):
            if age > self.state_timeout:
                self.set_mode(DAMP, f"(LowState is {1000 * age:.0f} ms old)")
            elif self.mode == POLICY and tilt > self.max_tilt:
                self.set_mode(DAMP, f"(tilt {math.degrees(tilt):.0f} deg)")
        nominal = abs(self.command[3] - C.NOMINAL_HEIGHT) < 0.04 and abs(self.command[4]) < 0.1
        if self.mode == POLICY and nominal:
            dev = np.abs(q[C.SDK_TO_POLICY] - C.Q_DEFAULT).max()
            now = time.monotonic()
            self.dev_since = (self.dev_since or now) if dev > self.max_joint_dev else None
            if self.dev_since is not None and now - self.dev_since > self.stuck_time:
                self.set_mode(DAMP, f"(joint {dev:.2f} rad from the default pose for {self.stuck_time} s)")
        else:
            self.dev_since = None

        q_des, kp, kd, obs, act = None, 0.0, self.damp_kd, None, None
        if self.mode == STAND:
            a = min((time.monotonic() - self.mode_t0) / self.stand_time, 1.0)
            a = 0.5 - 0.5 * math.cos(math.pi * a)  # smooth ramp
            q_des = (1 - a) * self.q_stand0 + a * C.Q_DEFAULT[C.POLICY_TO_SDK]
            kp, kd = self.stand_kp, self.stand_kd
        elif self.mode == POLICY:
            obs = self.policy.observation(gyro, quat, self.command, q, dq)
            q_des = self.policy(obs)
            act = self.policy.last_action.copy()
            if not np.all(np.isfinite(q_des)):
                self.set_mode(DAMP, "(non-finite action)")
                q_des = None
            kp, kd = C.KP, C.KD
        if self.mode in (PASSIVE, DAMP):
            q_des, kp, kd = None, 0.0, self.damp_kd

        for i in range(12):
            m = self.cmd.motor_cmd[i]
            m.q, m.dq, m.tau = (float(q_des[i]) if q_des is not None else POS_STOP), 0.0, 0.0
            m.kp, m.kd = kp, kd
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.pub.Write(self.cmd)
        self.log.append(dict(t=time.time(), mode=self.mode, command=self.command.copy(), q=q, dq=dq,
                             gyro=gyro, quat=quat, q_des=None if q_des is None else np.array(q_des),
                             obs=obs, action=act, state_age=age))

    def stand_done(self):
        return self.mode == STAND and time.monotonic() - self.mode_t0 > self.stand_time + 0.5

    def save_log(self, path):
        keys = ["t", "command", "q", "dq", "gyro", "quat", "state_age"]
        out = {k: np.array([r[k] for r in self.log]) for k in keys}
        out["mode"] = np.array([r["mode"] for r in self.log])
        out["q_des"] = np.array([r["q_des"] if r["q_des"] is not None else np.full(12, np.nan) for r in self.log])
        np.savez_compressed(path, **out)
