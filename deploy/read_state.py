"""Read-only check of the Go2 connection: prints LowState (joints, IMU, remote, rate). Sends nothing.

Robot (PC on Ethernet 192.168.123.x)::

    python read_state.py --iface enp0s31f6

Simulation (``sim/mujoco_sim.py`` running)::

    python read_state.py --sim
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

from go2_deploy import config as C
from go2_deploy.locomotion import projected_gravity
from run_loco import remote

msgs = []


def on_state(msg):
    msgs.append((time.monotonic(), msg))
    del msgs[:-200]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sim", action="store_true")
    p.add_argument("--iface", type=str, default=None)
    p.add_argument("--duration", type=float, default=0.0, help="0 = until Ctrl-C")
    args = p.parse_args()
    if args.sim:
        ChannelFactoryInitialize(1, "lo")
    else:
        ChannelFactoryInitialize(0, args.iface)
    sub = ChannelSubscriber("rt/lowstate", LowState_)
    sub.Init(on_state, 10)

    t0 = time.monotonic()
    while not msgs:
        if time.monotonic() - t0 > 5.0:
            sys.exit("[READ] no rt/lowstate in 5 s: check the cable, the IP 192.168.123.x and --iface")
        time.sleep(0.05)
    try:
        while not args.duration or time.monotonic() - t0 < args.duration:
            time.sleep(1.0)
            recent = [t for t, _ in msgs if t > time.monotonic() - 1.0]
            s = msgs[-1][1]
            q = np.array([s.motor_state[i].q for i in range(12)])
            temp = [s.motor_state[i].temperature for i in range(12)]
            rpy = np.degrees(s.imu_state.rpy)
            g = projected_gravity(np.array(s.imu_state.quaternion))
            lx, ly, rx, b = remote(s)
            pressed = [k for k, v in b.items() if v]
            print(f"\n[READ] {len(recent)} msg/s | battery {s.power_v:.1f} V | IMU rpy {rpy[0]:+.1f} {rpy[1]:+.1f} {rpy[2]:+.1f} deg"
                  f" | gravity {g[0]:+.2f} {g[1]:+.2f} {g[2]:+.2f} | remote lx {lx:+.2f} ly {ly:+.2f} rx {rx:+.2f} {pressed}")
            for leg in range(4):
                j = slice(3 * leg, 3 * leg + 3)
                name = C.SDK_JOINTS[3 * leg].split("_")[0]
                print(f"  {name}: hip {q[j][0]:+.2f} thigh {q[j][1]:+.2f} calf {q[j][2]:+.2f} rad"
                      f" | temp {temp[j][0]} {temp[j][1]} {temp[j][2]} C")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
