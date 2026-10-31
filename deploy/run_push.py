"""Push a box to a goal: pushing policy (10 Hz) -> locomotion policy (50 Hz) -> joint PD.

The robot and box poses come from motion capture (``go2_deploy/mocap.py``); in simulation
``sim/mujoco_sim.py --mocap_port 9870`` sends them. The goal is given in the mocap world frame.

Simulation::

    python sim/mujoco_sim.py --box 0.25 0.25 0.2 1.4 --box_xy 0.9 0 --goal 2.5 0.5 0.3 --mocap_port 9870 &
    python run_push.py --sim --box 0.25 0.25 0.2 --goal 2.5 0.5 0.3

Robot: ``--iface <eth> --remote``: START stands up, A starts pushing, B damps (latched).
"""

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize

from go2_deploy import config as C
from go2_deploy.controller import DAMP, PASSIVE, POLICY, STAND, Go2Controller
from go2_deploy.locomotion import projected_gravity
from go2_deploy.mocap import MocapReceiver
from go2_deploy.push import PushPolicy, box_yaw_error, yaw_from_quat
from run_loco import ROOT, release_sport_mode, remote

NOMINAL = np.array([0.0, 0.0, 0.0, C.NOMINAL_HEIGHT, 0.0])


def quat_rotate_inverse(q_wxyz, v):
    w, x, y, z = q_wxyz
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return r.T @ v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sim", action="store_true")
    p.add_argument("--iface", type=str, default=None)
    p.add_argument("--policy", type=str, default=os.path.join(ROOT, "policies/locomotion/policy.onnx"))
    p.add_argument("--push_policy", type=str, default=os.path.join(ROOT, "policies/push_3e/policy.onnx"))
    p.add_argument("--box", type=float, nargs=3, required=True, metavar=("DX", "DY", "DZ"), help="box size [m]")
    p.add_argument("--goal", type=float, nargs=3, required=True, metavar=("X", "Y", "YAW"))
    p.add_argument("--mocap_port", type=int, default=9870)
    p.add_argument("--timeout", type=float, default=50.0, help="episode length used in training [s]")
    p.add_argument("--max_mocap_age", type=float, default=0.2)
    p.add_argument("--remote", action="store_true")
    p.add_argument("--log", type=str, default=None)
    args = p.parse_args()
    if args.sim:
        ChannelFactoryInitialize(1, "lo")
    else:
        if not args.iface:
            sys.exit("--iface is required on the robot")
        ChannelFactoryInitialize(0, args.iface)
        if input("Area clear, box and goal placed, e-stop at hand? [y/N] ").strip().lower() != "y":
            sys.exit(0)
        release_sport_mode()

    mocap = MocapReceiver(args.mocap_port)
    push = PushPolicy(args.push_policy, args.box, args.goal)
    ctrl = Go2Controller(args.policy)
    ctrl.start()
    ctrl.wait_for_state()
    t0 = time.monotonic()
    while mocap.get() is None:
        if time.monotonic() - t0 > 5.0:
            sys.exit("no mocap packets: check the bridge and --mocap_port")
        time.sleep(0.01)
    print("[RUN] LowState and mocap received", flush=True)

    if not args.remote:
        ctrl.set_mode(STAND)
    t_next, t_policy, t_push, t_done, k = time.monotonic(), None, None, None, 0
    result, prev, log = "aborted", {}, []
    try:
        while True:
            now = time.monotonic()
            if args.remote:
                b = remote(ctrl.state)[3]
                edge = {n: v and not prev.get(n, False) for n, v in b.items()}
                prev = b
                if b["B"]:
                    ctrl.set_mode(DAMP, "(B on the remote)")
                elif edge["start"] and ctrl.mode == PASSIVE:
                    ctrl.set_mode(STAND)
                elif edge["A"] and ctrl.mode == STAND and ctrl.stand_done():
                    ctrl.set_mode(POLICY)
                    t_policy = now
            elif ctrl.mode == STAND and ctrl.stand_done():
                ctrl.set_mode(POLICY)
                t_policy = now
            if ctrl.mode == DAMP:
                result = "damped: " + ctrl.reason
                break

            m = mocap.get()
            robot, box, vel_w, age = m
            box_xyyaw = np.array([box[0], box[1], yaw_from_quat(box[3:7])])
            e_pos = math.hypot(box[0] - args.goal[0], box[1] - args.goal[1])
            e_yaw = box_yaw_error(box_xyyaw[2], args.goal[2], args.box)
            if ctrl.mode == POLICY:
                if t_push is None and now - t_policy > 1.0:  # settle on the nominal posture first
                    t_push = now
                    print("[RUN] pushing", flush=True)
                if t_push is not None and t_done is None:
                    if e_pos < C.GOAL_POS_TOL and abs(e_yaw) < C.GOAL_YAW_TOL:
                        result = f"success in {now - t_push:.1f} s (error {100 * e_pos:.1f} cm, {math.degrees(e_yaw):+.1f} deg)"
                        t_done = now
                    elif now - t_push > args.timeout:
                        result = f"time out (error {100 * e_pos:.1f} cm, {math.degrees(e_yaw):+.1f} deg)"
                        t_done = now
                    elif age > args.max_mocap_age:
                        result = f"mocap lost ({1000 * age:.0f} ms)"
                        t_done = now
                    elif k % round(C.PUSH_DT / C.POLICY_DT) == 0:
                        _, _, _, _, gyro, quat = ctrl._read()
                        obs = push.observation(robot[:2], yaw_from_quat(robot[3:7]), box_xyyaw,
                                               quat_rotate_inverse(robot[3:7], vel_w), gyro, projected_gravity(quat))
                        ctrl.set_command(push(obs))
                        log.append(dict(t=now - t_push, obs=obs, raw=push.last_action.copy(), cmd=ctrl.command.copy(),
                                        robot=robot, box=box, e_pos=e_pos, e_yaw=e_yaw))
                    k += 1
                if t_done is not None:
                    ctrl.set_command(NOMINAL)
                    if now - t_done > 2.0:
                        break
            ctrl.step()
            t_next += C.POLICY_DT
            time.sleep(max(0.0, t_next - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        print(f"[RESULT] {result}", flush=True)
        ctrl.set_mode(DAMP, "(exit)")
        for _ in range(25):
            ctrl.step()
            time.sleep(C.POLICY_DT)
        if args.log:
            ctrl.save_log(args.log)
            np.savez_compressed(args.log.replace(".npz", "") + ".push.npz", result=result,
                                **{n: np.array([r[n] for r in log]) for n in (log[0] if log else {})})
            print(f"[RUN] log {args.log}")


if __name__ == "__main__":
    main()
