"""Run the locomotion policy on unitree_mujoco or on the Go2 EDU.

Simulation (start ``sim/mujoco_sim.py`` first)::

    python run_loco.py --sim --script demo

Robot (PC on Ethernet 192.168.123.x, robot hanging first)::

    python run_loco.py --iface enp3s0 --remote

With ``--remote`` the Unitree wireless remote drives it: START stands up, A starts the policy, SELECT lies
down gently, B damps (latched, emergency: the robot drops), left stick = vx/vy, right stick x = wz, up/down arrows = height, X/Y = pitch.
``--script`` runs a fixed command sequence instead (for sim2sim tests).
"""

import argparse
import os
import signal
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize

from go2_deploy import config as C
from go2_deploy.controller import DAMP, PASSIVE, POLICY, STAND, Go2Controller

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAND_DOWN_S = 4.0
STICK_RATE = np.array([1.0, 1.0, 2.0])  # largest change of the stick command (vx, vy, wz) per second

# (duration [s], vx, vy, wz, h, pitch [deg]) after standing up
SCRIPTS = {
    "demo": [
        (3, 0.0, 0.0, 0.0, 0.27, 0), (4, 0.5, 0.0, 0.0, 0.27, 0), (4, 1.0, 0.0, 0.0, 0.27, 0),
        (3, -0.4, 0.0, 0.0, 0.27, 0), (4, 0.0, 0.4, 0.0, 0.27, 0), (4, 0.0, 0.0, 1.0, 0.27, 0),
        (4, 0.3, 0.0, -0.6, 0.27, 0), (3, 0.0, 0.0, 0.0, 0.18, 0), (4, 0.3, 0.0, 0.0, 0.20, 10),
        (4, 0.0, 0.0, 0.0, 0.25, 25), (3, 0.0, 0.0, 0.0, 0.32, -15), (3, 0.0, 0.0, 0.0, 0.27, 0),
    ],
    "stand": [(10, 0.0, 0.0, 0.0, 0.27, 0)],
    "back": [(3, 0.0, 0.0, 0.0, 0.27, 0), (5, -0.2, 0.0, 0.0, 0.27, 0), (5, -0.4, 0.0, 0.0, 0.27, 0), (3, 0.0, 0.0, 0.0, 0.27, 0)],
    "push_posture": [(3, 0.0, 0.0, 0.0, 0.27, 0), (10, 0.35, 0.0, 0.0, 0.20, 11), (3, 0.0, 0.0, 0.0, 0.27, 0)],
    "hold_push": [(5, 0.0, 0.0, 0.0, 0.27, 0), (120, 0.0, 0.0, 0.0, 0.20, 10)],  # motor heating check
}


def remote(state):
    """Unitree wireless remote: (lx, ly, rx, buttons dict) from LowState.wireless_remote."""
    w = bytes(state.wireless_remote)
    b1, b2 = w[2], w[3]
    bit = lambda b, i: bool((b >> (7 - i)) & 1)  # noqa: E731
    buttons = dict(start=bit(b1, 5), select=bit(b1, 4), up=bit(b2, 3), down=bit(b2, 1),
                   A=bit(b2, 7), B=bit(b2, 6), X=bit(b2, 5), Y=bit(b2, 4))
    lx, rx = struct.unpack("f", w[4:8])[0], struct.unpack("f", w[8:12])[0]
    ly = struct.unpack("f", w[20:24])[0]
    return lx, ly, rx, buttons


def release_sport_mode():
    from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
    from unitree_sdk2py.go2.sport.sport_client import SportClient

    sc, msc = SportClient(), MotionSwitcherClient()
    for c in (sc, msc):
        c.SetTimeout(5.0)
        c.Init()
    _, result = msc.CheckMode()
    while result["name"]:
        print(f"[RUN] releasing sport mode '{result['name']}' (the robot lies down)")
        sc.StandDown()
        time.sleep(STAND_DOWN_S)  # let the factory controller finish lying down: releasing earlier drops the robot
        msc.ReleaseMode()
        time.sleep(1.0)
        _, result = msc.CheckMode()


def main():
    # stopping the program (SIGINT, SIGTERM) lies the robot down: started in the background (onboard.sh) SIGINT comes
    # ignored and the program was killed 10 s later with the robot left standing on its last command
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    p = argparse.ArgumentParser()
    p.add_argument("--sim", action="store_true", help="unitree_mujoco: DDS domain 1 on lo")
    p.add_argument("--iface", type=str, default=None, help="robot network interface (DDS domain 0)")
    p.add_argument("--policy", type=str, default=os.path.join(ROOT, "policies/locomotion/policy.onnx"))
    p.add_argument("--script", type=str, default=None, choices=sorted(SCRIPTS))
    p.add_argument("--remote", action="store_true")
    p.add_argument("--log", type=str, default=None)
    args = p.parse_args()
    if args.sim:
        ChannelFactoryInitialize(1, "lo")
    else:
        if not args.iface:
            sys.exit("--iface is required on the robot")
        ChannelFactoryInitialize(0, args.iface)
        if input("Robot hanging or lying, area clear, e-stop at hand? [y/N] ").strip().lower() != "y":
            sys.exit(0)
        release_sport_mode()

    ctrl = Go2Controller(args.policy)
    ctrl.start()
    ctrl.wait_for_state()
    print("[RUN] LowState received")

    plan = None
    if args.script:
        plan, t_acc = [], 0.0
        for seg in SCRIPTS[args.script]:
            t_acc += seg[0]
            plan.append((t_acc, np.array([seg[1], seg[2], seg[3], seg[4], np.radians(seg[5])])))
        ctrl.set_mode(STAND)

    t_next, t_policy = time.monotonic(), None
    h, pitch, prev = C.NOMINAL_HEIGHT, 0.0, {}
    stick_cmd = np.zeros(3)
    try:
        while True:
            if plan is not None:
                if ctrl.mode == STAND and ctrl.stand_done():
                    ctrl.set_mode(POLICY)
                    t_policy = time.monotonic()
                if ctrl.mode == POLICY:
                    el = time.monotonic() - t_policy
                    seg = next((c for t_end, c in plan if el < t_end), None)
                    if seg is None:
                        break
                    ctrl.set_command(seg)
                if ctrl.mode == DAMP:
                    break
            elif args.remote:
                lx, ly, rx, b = remote(ctrl.state)
                edge = {k: v and not prev.get(k, False) for k, v in b.items()}
                prev = b
                if b["B"]:
                    ctrl.set_mode(DAMP, "(B on the remote)")
                elif edge["select"]:
                    ctrl.lie_down()
                elif edge["start"] and ctrl.mode == PASSIVE:
                    ctrl.set_mode(STAND)
                elif edge["A"] and ctrl.mode == STAND and ctrl.stand_done():
                    ctrl.set_mode(POLICY)
                h += 0.01 * (edge["up"] - edge["down"])
                pitch += np.radians(5) * (edge["X"] - edge["Y"])
                h, pitch = float(np.clip(h, *C.HEIGHT_RANGE)), float(np.clip(pitch, -0.6, 0.6))
                dz = lambda v: 0.0 if abs(v) < 0.1 else v  # noqa: E731
                target = np.array([0.8 * dz(ly), -0.4 * dz(lx), -1.0 * dz(rx)])
                stick_cmd += np.clip(target - stick_cmd, -STICK_RATE * C.POLICY_DT, STICK_RATE * C.POLICY_DT)
                ctrl.set_command([*stick_cmd, h, pitch])
                if ctrl.mode == DAMP:  # lying down finished, or an emergency: save the log and leave
                    break
            ctrl.step()
            t_next += C.POLICY_DT
            time.sleep(max(0.0, t_next - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.finish()
        if args.log:
            ctrl.save_log(args.log)
            print(f"[RUN] log {args.log}")


if __name__ == "__main__":
    main()
