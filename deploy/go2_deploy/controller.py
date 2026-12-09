"""Low-level Go2 controller over unitree_sdk2 (DDS). The same code drives unitree_mujoco and the robot.

States: PASSIVE (damping) -> STAND (fold the legs under the body, then ramp to the default pose)
-> POLICY -> LIE (ramp back to the folded pose, then damping) or DAMP (emergency, latched). Folding first matters: on the real robot, standing up straight
from the splayed passive pose left the feet stuck wide (hips at +-0.35 rad) and the hips fighting each
other through the floor until the motors overheated (2026-11-05).
Safety: DAMP when the trunk tilts more than ``max_tilt_deg``, when LowState stops arriving, when the
policy output is not finite, when a motor gets hotter than ``max_temp`` C, when the joints stop
tracking the targets (1 s mean error above ``max_track_err`` rad: the robot collapsed; 0.33 rad at most
while standing on the real robot, 0.23 in sim2sim walking, 0.56 after the overheating collapse), or
when, with the nominal posture commanded, a joint stays more than ``max_joint_dev`` rad from the
default pose for ``stuck_time`` s (a leg trapped in a split: 1.16 rad in sim2sim; walking at the
nominal posture stays below 0.8 rad, other postures reach 1.15 rad).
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

PASSIVE, STAND, POLICY, LIE, DAMP = "PASSIVE", "STAND", "POLICY", "LIE", "DAMP"
POS_STOP, VEL_STOP = 2.146e9, 16000.0  # "no position/velocity target" in LowCmd
Q_FOLDED = np.array([C.Q_DEFAULT[C.POLICY_TO_SDK][i] if i % 3 == 0 else (1.36, -2.65)[i % 3 - 1] for i in range(12)])
# lying pose of the Unitree stand-down example (SDK order FR, FL, RR, RL): hips slightly inward, so the folded legs
# stay under the body when they are let go (from Q_FOLDED, hips outward, the rear legs splayed out)
Q_LIE = np.array([0.0473, 1.2219, -2.4438, -0.0473, 1.2219, -2.4438] * 2)


class Go2Controller:
    def __init__(self, policy_path, fold_time=1.5, stand_time=2.5, lie_time=3.0, stand_kp=40.0, stand_kd=1.0, damp_kd=3.0,
                 max_tilt_deg=50.0, state_timeout=0.1, max_joint_dev=1.0, stuck_time=1.5, max_temp=70,
                 warn_temp=60, max_track_err=0.45):
        self.policy = LocomotionPolicy(policy_path)
        self.lie_time, self.lie_rise_time, self.lie_hold_time, self.lie_release_time = lie_time, 1.5, 1.0, 2.0
        self.rest_kp = 20.0  # holding the folded legs while lying
        self.fold_time, self.stand_time, self.stand_kp, self.stand_kd = fold_time, stand_time, stand_kp, stand_kd
        self.damp_kd, self.max_temp, self.warn_temp, self.max_track_err = damp_kd, max_temp, warn_temp, max_track_err
        self.track_err, self.temp_print_t = 0.0, 0.0
        self.last_q_des, self.last_kp = None, 0.0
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
        if mode in (STAND, LIE):
            self.q_stand0 = self._read()[2].copy()
        if mode == LIE and self.last_q_des is not None:
            # start from the joint torques that are holding the robot up: from the measured pose they would drop to zero
            self.q_stand0 += self.last_kp / self.stand_kp * (self.last_q_des - self.q_stand0)
        if mode == POLICY:
            # hips only: the calves sag ~0.2 rad under the body weight with the stand gains, which is normal
            dev = np.abs(self._read()[2] - C.Q_DEFAULT[C.POLICY_TO_SDK])[0::3]
            print(f"[CTRL] stand pose hip error: max {dev.max():.2f} rad ({C.SDK_JOINTS[3 * int(dev.argmax())]})"
                  + ("  <-- feet stuck wide? lie it down and stand again" if dev.max() > 0.15 else ""), flush=True)
            self.policy.reset()
            self.track_err = 0.0
        self.mode, self.mode_t0, self.reason = mode, time.monotonic(), reason

    def set_command(self, cmd):
        self.command = clip_command(cmd)

    def _read(self):
        with self.lock:
            s, age = self.state, time.monotonic() - self.state_t
        q = np.array([s.motor_state[i].q for i in range(12)])
        dq = np.array([s.motor_state[i].dq for i in range(12)])
        return s, age, q, dq, np.array(s.imu_state.gyroscope), np.array(s.imu_state.quaternion)

    def _check_temperature(self, s):
        temp = np.array([s.motor_state[i].temperature for i in range(12)])
        hot = int(temp.argmax())
        now = time.monotonic()
        if now - self.temp_print_t > 5.0 or (temp[hot] >= self.warn_temp and now - self.temp_print_t > 1.0):
            warn = "  <-- HOT" if temp[hot] >= self.warn_temp else ""
            print(f"[CTRL] {self.mode} | hottest motor {C.SDK_JOINTS[hot]} {temp[hot]} C | battery {s.power_v:.1f} V{warn}",
                  flush=True)
            self.temp_print_t = now
        if self.mode in (STAND, POLICY, LIE) and temp[hot] > self.max_temp:
            self.set_mode(DAMP, f"({C.SDK_JOINTS[hot]} at {temp[hot]} C)")
        return temp

    def step(self):
        """One 20 ms control step: read the state, compute the joint targets, publish LowCmd."""
        s, age, q, dq, gyro, quat = self._read()
        g = projected_gravity(quat)
        tilt = math.acos(min(max(-g[2], -1.0), 1.0))
        if self.mode in (STAND, POLICY, LIE):
            if age > self.state_timeout:
                self.set_mode(DAMP, f"(LowState is {1000 * age:.0f} ms old)")
            elif self.mode == POLICY and tilt > self.max_tilt:
                self.set_mode(DAMP, f"(tilt {math.degrees(tilt):.0f} deg)")
        temp = self._check_temperature(s)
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
        ramp = lambda x: 0.5 - 0.5 * math.cos(math.pi * min(max(x, 0.0), 1.0))  # noqa: E731
        if self.mode == LIE:
            el = time.monotonic() - self.mode_t0
            # first back to the normal standing pose: from the policy posture the weight is too far forward and it dives
            q_stand = C.Q_DEFAULT[C.POLICY_TO_SDK]
            if el < self.lie_rise_time:
                a = ramp(el / self.lie_rise_time)
                q_des = (1 - a) * self.q_stand0 + a * q_stand
            else:
                a = ramp((el - self.lie_rise_time - self.lie_hold_time) / self.lie_time)
                q_des = (1 - a) * q_stand + a * Q_LIE
            kp, kd = self.stand_kp, self.stand_kd
            # folded and resting on the belly: let go of the legs gradually, as the factory stand-down does; cutting
            # the stiffness at once let the legs splay out and the body drop
            rel = el - (self.lie_rise_time + self.lie_hold_time + self.lie_time + 0.5)
            if rel > 0.0:
                a = ramp(rel / self.lie_release_time)
                kp, kd = (1 - a) * self.stand_kp + a * self.rest_kp, (1 - a) * self.stand_kd + a * self.damp_kd
            if rel > self.lie_release_time:
                self.set_mode(DAMP, "(lying down)")
                q_des, kp, kd = None, 0.0, self.damp_kd
        elif self.mode == STAND:
            el = time.monotonic() - self.mode_t0
            if el < self.fold_time:  # fold the legs under the body while it still lies on the ground
                a = ramp(el / self.fold_time)
                q_des = (1 - a) * self.q_stand0 + a * Q_FOLDED
            else:
                a = ramp((el - self.fold_time) / self.stand_time)
                q_des = (1 - a) * Q_FOLDED + a * C.Q_DEFAULT[C.POLICY_TO_SDK]
            kp, kd = self.stand_kp, self.stand_kd
        elif self.mode == POLICY:
            obs = self.policy.observation(gyro, quat, self.command, q, dq)
            q_des = self.policy(obs)
            act = self.policy.last_action.copy()
            if not np.all(np.isfinite(q_des)):
                self.set_mode(DAMP, "(non-finite action)")
                q_des = None
            kp, kd = C.KP, C.KD
            if q_des is not None:
                self.track_err = 0.98 * self.track_err + 0.02 * float(np.abs(q_des - q).mean())  # ~1 s mean
                if self.track_err > self.max_track_err:
                    self.set_mode(DAMP, f"(joints not tracking: {self.track_err:.2f} rad, collapsed?)")
                    q_des = None
        if self.mode in (PASSIVE, DAMP):
            q_des, kp, kd = None, 0.0, self.damp_kd
            lying = self.reason == "(lying down)" if self.mode == DAMP else np.abs(q - Q_LIE).max() < 0.35
            if lying:
                # lying folded (after lying down, or already so when the program starts): keep the legs softly under
                # the body, as the factory controller does (fully limp, the rear legs splay out under the weight);
                # an emergency, or any other pose, damps fully
                q_des, kp = Q_LIE, self.rest_kp
        self.last_q_des, self.last_kp = q_des, kp

        for i in range(12):
            m = self.cmd.motor_cmd[i]
            m.q, m.dq, m.tau = (float(q_des[i]) if q_des is not None else POS_STOP), 0.0, 0.0
            m.kp, m.kd = kp, kd
        self.cmd.crc = self.crc.Crc(self.cmd)
        self.pub.Write(self.cmd)
        self.log.append(dict(t=time.time(), mode=self.mode, command=self.command.copy(), q=q, dq=dq,
                             gyro=gyro, quat=quat, q_des=None if q_des is None else np.array(q_des),
                             obs=obs, action=act, state_age=age, temp=temp, foot=list(s.foot_force)))

    def lie_down(self):
        """Start lying down gently; does nothing unless the robot is standing."""
        if self.mode in (STAND, POLICY):
            self.set_mode(LIE)

    def finish(self):
        """End of a run: lie down gently if standing, then damp. Blocks until done."""
        self.lie_down()
        while self.mode == LIE:
            self.step()
            time.sleep(C.POLICY_DT)
        if self.mode != DAMP:  # keep the reason: after lying down the legs stay held
            self.set_mode(DAMP, "(exit)")
        for _ in range(25):
            self.step()
            time.sleep(C.POLICY_DT)

    def stand_done(self):
        return self.mode == STAND and time.monotonic() - self.mode_t0 > self.fold_time + self.stand_time + 0.5

    def save_log(self, path):
        keys = ["t", "command", "q", "dq", "gyro", "quat", "state_age", "temp", "foot"]
        out = {k: np.array([r[k] for r in self.log]) for k in keys}
        out["mode"] = np.array([r["mode"] for r in self.log])
        out["q_des"] = np.array([r["q_des"] if r["q_des"] is not None else np.full(12, np.nan) for r in self.log])
        np.savez_compressed(path, **out)
