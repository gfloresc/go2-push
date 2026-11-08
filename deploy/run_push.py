"""Push a box to a goal: pushing policy (10 Hz) -> locomotion policy (50 Hz) -> joint PD.

The robot and box poses come from motion capture (``go2_deploy/mocap.py``); in simulation
``sim/mujoco_sim.py --mocap_port 9870`` sends them. The goal is given in the mocap world frame.

Simulation::

    python sim/mujoco_sim.py --box 0.25 0.25 0.2 1.4 --box_xy 0.9 0 --goal 2.5 0.5 0.3 --mocap_port 9870 &
    python run_push.py --sim --box 0.25 0.25 0.2 --goal 2.5 0.5 0.3

``--odom`` estimates the robot pose with leg odometry and places the box from its measurement relative to the
robot, as on the real robot; ``--tag_correct`` adds a simulated floor tag beside the goal. After the goal the robot
brakes, backs off and stands up (``go2_deploy.push.FinishSequence``).

Robot: ``--iface <eth> --remote``: START stands up, A starts pushing, B damps (latched). It still needs a mocap
bridge: the on-board perception is not written yet.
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
from go2_deploy.odometry import LegOdometry, quat_to_matrix
from go2_deploy.push import FinishSequence, PushPolicy, box_yaw_error, camera_model, to_yaw_frame, yaw_from_quat
from run_loco import ROOT, release_sport_mode, remote

# simulated floor tag: beside the goal (the box ends on top of the goal), inside the RealSense floor footprint
TAG_OFFSET, TAG_RANGE, TAG_HALF_FOV, TAG_NOISE, TAG_GAIN = 0.6, (0.54, 1.94), math.radians(35.0), 0.01, 0.3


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
    p.add_argument("--push_policy", type=str, default=os.path.join(ROOT, "policies/push_3h/policy.onnx"))
    p.add_argument("--odom", action="store_true", help="robot pose and velocity from leg odometry instead of mocap (the box still comes from mocap)")
    p.add_argument("--tag_correct", action="store_true", help="with --odom: correct the drift with a simulated floor tag beside the goal")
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
    odom = LegOdometry()
    finish, tag_seen = None, 0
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
            s = ctrl.state
            q_s, dq_s = [s.motor_state[i].q for i in range(12)], [s.motor_state[i].dq for i in range(12)]
            quat_s, gyro_s = np.array(s.imu_state.quaternion), np.array(s.imu_state.gyroscope)
            est_xy, est_yaw, est_vel = odom.update(q_s, dq_s, quat_s, gyro_s, s.foot_force, C.POLICY_DT)
            true_yaw = yaw_from_quat(robot[3:7])
            if ctrl.mode != POLICY or t_push is None:  # the odometry starts where the robot is when pushing starts
                odom.set_pose(robot[:2], true_yaw)
            box_est, e_pos_est, e_yaw_est = box_xyyaw, e_pos, e_yaw
            if args.odom:
                robot_xy, robot_yaw, vel_b = est_xy, est_yaw, est_vel
                # as on the robot: the box is measured relative to the robot and placed with the estimated pose
                rx, ry = to_yaw_frame(box[:2], robot[:2], true_yaw)
                c_e, s_e = math.cos(est_yaw), math.sin(est_yaw)
                box_est = np.array([est_xy[0] + c_e * rx - s_e * ry, est_xy[1] + s_e * rx + c_e * ry, box_xyyaw[2] - true_yaw + est_yaw])
                e_pos_est = math.hypot(box_est[0] - args.goal[0], box_est[1] - args.goal[1])
                e_yaw_est = box_yaw_error(box_est[2], args.goal[2], args.box)
                if args.tag_correct and t_push is not None and k % round(C.PUSH_DT / C.POLICY_DT) == 0:
                    # simulated floor tag beside the goal: seen in the RealSense floor footprint, relative measurement
                    c_g, s_g = math.cos(args.goal[2]), math.sin(args.goal[2])
                    tag = (args.goal[0] - s_g * TAG_OFFSET, args.goal[1] + c_g * TAG_OFFSET)
                    tx, ty = to_yaw_frame(tag, robot[:2], true_yaw)
                    if TAG_RANGE[0] < tx < TAG_RANGE[1] and abs(math.atan2(ty, tx)) < TAG_HALF_FOV:
                        tx, ty = tx + np.random.normal(0.0, TAG_NOISE), ty + np.random.normal(0.0, TAG_NOISE)
                        odom.correct_xy((tag[0] - c_e * tx + s_e * ty, tag[1] - s_e * tx - c_e * ty), TAG_GAIN)
                        tag_seen += 1
            else:
                robot_xy, robot_yaw, vel_b = np.array(robot[:2]), true_yaw, quat_rotate_inverse(robot[3:7], vel_w)
            if ctrl.mode == POLICY:
                if t_push is None and now - t_policy > 1.0:  # settle on the nominal posture first
                    t_push = now
                    print("[RUN] pushing", flush=True)
                if t_push is not None and t_done is None:
                    if e_pos_est < C.GOAL_POS_TOL and abs(e_yaw_est) < C.GOAL_YAW_TOL:
                        result = f"success in {now - t_push:.1f} s (true error {100 * e_pos:.1f} cm, {math.degrees(e_yaw):+.1f} deg)"
                        t_done = now
                        finish, box_at_goal = FinishSequence(ctrl.command[3:], robot_xy), box_xyyaw.copy()
                    elif now - t_push > args.timeout:
                        result = f"time out (error {100 * e_pos:.1f} cm, {math.degrees(e_yaw):+.1f} deg)"
                        t_done = now
                    elif age > args.max_mocap_age:
                        result = f"mocap lost ({1000 * age:.0f} ms)"
                        t_done = now
                    elif k % round(C.PUSH_DT / C.POLICY_DT) == 0:
                        _, _, _, _, gyro, quat = ctrl._read()
                        # simulated perception: true box pose through the training camera model
                        cam_z = robot[2] + (quat_to_matrix(robot[3:7]) @ np.array([C.CAM_X, 0.0, C.CAM_Z]))[2]
                        visible, covered = camera_model(robot[:2], true_yaw, cam_z, box[:3], box_xyyaw[2], args.box)
                        first = push.last_seen is None
                        obs = push.observation(robot_xy, robot_yaw, box_est if visible or first else None, covered,
                                               vel_b, gyro, projected_gravity(quat))
                        ctrl.set_command(push(obs))
                        log.append(dict(t=now - t_push, obs=obs, raw=push.last_action.copy(), cmd=ctrl.command.copy(),
                                        robot=robot, box=box, e_pos=e_pos, e_yaw=e_yaw, odom_xy=est_xy, odom_yaw=est_yaw,
                                        odom_vel=est_vel, true_vel=quat_rotate_inverse(robot[3:7], vel_w), stance=odom.n_stance))
                    k += 1
                if finish is not None:
                    cmd = finish.step(C.POLICY_DT, robot_xy)
                    if cmd is None:
                        moved = 100 * math.hypot(box[0] - box_at_goal[0], box[1] - box_at_goal[1])
                        result += (f"; box moved {moved:.1f} cm while leaving, final error {100 * e_pos:.1f} cm, "
                                   f"{math.degrees(e_yaw):+.1f} deg, robot at {math.hypot(robot[0] - box[0], robot[1] - box[1]):.2f} m from the box")
                        break
                    ctrl.set_command(cmd)
                elif t_done is not None:  # time out or lost tracking: stop in place
                    ctrl.set_command([0.0, 0.0, 0.0, C.NOMINAL_HEIGHT, 0.0])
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
