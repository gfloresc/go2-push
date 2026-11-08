"""Leg + IMU odometry: replaces the factory odometry, which is not available under low-level control.

Each foot in contact is assumed still, so the base velocity is minus the foot velocity seen from the base. The
median over the stance feet rejects a slipping foot. Yaw and tilt come from the IMU, and the position integrates
the velocity. It is good for velocity and for a few metres of travel; it drifts, so absolute references (floor
tags) must correct it.

``foot_force`` units are not calibrated on the robot, so contact is decided against a running min/max envelope of
each foot instead of a fixed force.
"""

import math

import numpy as np

# Go2 leg geometry (unitree_mujoco go2.xml), SDK leg order FR, FL, RR, RL
_HIP_X, _HIP_Y, _THIGH_Y, _L = 0.1934, 0.0465, 0.0955, 0.213
_SX = np.array([1.0, 1.0, -1.0, -1.0])
_SY = np.array([-1.0, 1.0, -1.0, 1.0])


def leg_fk(leg, q):
    """Foot position in the base frame, for SDK leg index ``leg`` and joints ``(hip, thigh, calf)``."""
    h, t, c = q
    # in the thigh frame: thigh along -z, then the calf
    x = -_L * (math.sin(t) + math.sin(t + c))
    z = -_L * (math.cos(t) + math.cos(t + c))
    y = _SY[leg] * _THIGH_Y
    ch, sh = math.cos(h), math.sin(h)
    return np.array([_SX[leg] * _HIP_X + x, _SY[leg] * _HIP_Y + ch * y - sh * z, sh * y + ch * z])


def quat_to_matrix(q_wxyz):
    w, x, y, z = q_wxyz
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class LegOdometry:
    def __init__(self, contact_frac=0.4, vel_tau=0.04, envelope_tau=3.0):
        self.contact_frac, self.vel_tau, self.envelope_tau = contact_frac, vel_tau, envelope_tau
        self.reset()

    def reset(self, xy=(0.0, 0.0), yaw=0.0):
        self.vel_b = np.zeros(3)
        self.f_lo, self.f_hi = None, None
        self.n_stance = 0
        self.set_pose(xy, yaw)

    def set_pose(self, xy, yaw):
        """Set the pose (start, or a correction from an absolute reference); the contact levels are kept."""
        self.xy = np.array(xy, dtype=float)
        self.yaw = float(yaw)
        self.yaw_offset = None  # IMU yaw is relative to its own start

    def correct_xy(self, xy, gain):
        """Pull the position toward an absolute measurement (floor tag)."""
        self.xy += gain * (np.asarray(xy, dtype=float) - self.xy)

    def contacts(self, foot_force, dt):
        f = np.asarray(foot_force, dtype=float)
        if self.f_lo is None:
            self.f_lo, self.f_hi = np.minimum(f, 0.0), f + 1.0
        a = min(dt / self.envelope_tau, 1.0)
        # the unloaded level is the lowest seen (so a robot standing still has all feet down);
        # the loaded level jumps to new peaks and relaxes slowly
        self.f_lo = np.minimum(self.f_lo, f)
        self.f_hi = np.maximum(self.f_hi + a * (f - self.f_hi), f)
        span = np.maximum(self.f_hi - self.f_lo, 1e-6)
        return (f - self.f_lo) / span > self.contact_frac

    def update(self, q_sdk, dq_sdk, quat_wxyz, gyro, foot_force, dt):
        """One step. Returns ``(xy, yaw, velocity in the base frame)``."""
        q, dq = np.asarray(q_sdk), np.asarray(dq_sdk)
        gyro = np.asarray(gyro, dtype=float)
        stance = self.contacts(foot_force, dt)
        v = []
        eps = 1e-4
        for leg in range(4):
            if not stance[leg]:
                continue
            qi, dqi = q[3 * leg:3 * leg + 3], dq[3 * leg:3 * leg + 3]
            p = leg_fk(leg, qi)
            v_rel = (leg_fk(leg, qi + eps * dqi) - leg_fk(leg, qi - eps * dqi)) / (2 * eps)
            v.append(-(v_rel + np.cross(gyro, p)))
        self.n_stance = len(v)
        if v:
            meas = np.median(np.array(v), axis=0) if len(v) >= 3 else np.mean(np.array(v), axis=0)
            self.vel_b += min(dt / self.vel_tau, 1.0) * (meas - self.vel_b)
        R = quat_to_matrix(quat_wxyz)
        imu_yaw = math.atan2(R[1, 0], R[0, 0])
        if self.yaw_offset is None:
            self.yaw_offset = self.yaw - imu_yaw
        self.yaw = math.atan2(math.sin(imu_yaw + self.yaw_offset), math.cos(imu_yaw + self.yaw_offset))
        # tilt from the IMU, heading from the odometry frame
        c, s = math.cos(self.yaw_offset), math.sin(self.yaw_offset)
        v_i = R @ self.vel_b
        self.xy += dt * np.array([c * v_i[0] - s * v_i[1], s * v_i[0] + c * v_i[1]])
        return self.xy.copy(), self.yaw, self.vel_b.copy()
