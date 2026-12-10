"""Push a box to a goal: pushing policy (10 Hz) -> locomotion policy (50 Hz) -> joint PD.

The robot and box poses come from motion capture (``go2_deploy/mocap.py``); in simulation
``sim/mujoco_sim.py --mocap_port 9870`` sends them. The goal is given in the mocap world frame.

Simulation::

    python sim/mujoco_sim.py --box 0.25 0.25 0.2 1.4 --box_xy 0.9 0 --goal 2.5 0.5 0.3 --mocap_port 9870 &
    python run_push.py --sim --box 0.25 0.25 0.2 --goal 2.5 0.5 0.3

``--odom`` estimates the robot pose with leg odometry and places the box from its measurement relative to the
robot, as on the real robot; ``--tag_correct`` adds a simulated floor tag beside the goal. After the goal the robot
brakes, backs off and stands up (``go2_deploy.push.FinishSequence``).

``--tags PORT``: on-board perception. The box and the goal come from AprilTag detections (``go2_deploy.tag_link``, sent
by the Jetson or by ``sim/mujoco_sim.py --tags PORT``), the robot pose from leg odometry started where the robot is
when pushing starts (that is the frame of ``--goal``), corrected with the GOAL floor tag. In simulation the mocap
packets are still read, only to measure the true error.

Robot: ``--iface <eth> --remote``: START stands up, A starts pushing, B damps (latched).
"""

import argparse
import math
import os
import signal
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
from go2_deploy import tags as TG
from go2_deploy.push import FinishSequence, PushPolicy, box_yaw_error, camera_model, to_yaw_frame, wrap, yaw_from_quat
from go2_deploy.lio_link import LioReceiver, map_goal_to_frame
from go2_deploy.tag_link import TagReceiver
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
    # stopping the program (SIGINT, SIGTERM) lies the robot down: started in the background (onboard.sh) SIGINT comes
    # ignored and the program was killed 10 s later with the robot left standing on its last command
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    p = argparse.ArgumentParser()
    p.add_argument("--sim", action="store_true")
    p.add_argument("--iface", type=str, default=None)
    p.add_argument("--policy", type=str, default=os.path.join(ROOT, "policies/locomotion/policy.onnx"))
    p.add_argument("--push_policy", type=str, default=os.path.join(ROOT, "policies/push_3h/policy.onnx"))
    p.add_argument("--odom", action="store_true", help="robot pose and velocity from leg odometry instead of mocap (the box still comes from mocap)")
    p.add_argument("--tag_correct", action="store_true", help="with --odom: correct the drift with a simulated floor tag beside the goal")
    p.add_argument("--box", type=float, nargs=3, required=True, metavar=("DX", "DY", "DZ"), help="box size [m]")
    p.add_argument("--goal", type=float, nargs=3, default=None, metavar=("X", "Y", "YAW"),
                   help="goal in the frame of the robot when the push starts")
    p.add_argument("--goal_map", type=float, nargs=3, default=None, metavar=("X", "Y", "YAW"),
                   help="goal in the room map (needs --lio and the bridge started with ROOM_MAP): the robot relocalizes "
                        "when the policy starts, so it can start anywhere")
    p.add_argument("--box_start", type=float, nargs=2, default=None, metavar=("FWD", "LEFT"),
                   help="box not seen at A: start from this box position in the robot frame [m] (as in training, where an "
                        "out-of-view box starts with its true pose in the policy memory, marked unseen); the tags take over")
    p.add_argument("--keep_box_yaw", action="store_true",
                   help="position only: the goal yaw given to the policy is always the box's current yaw")
    p.add_argument("--max_vy", type=float, default=None, help="limit the lateral speed the push policy asks for [m/s]")
    p.add_argument("--max_wz", type=float, default=None, help="limit the turn rate the push policy asks for [rad/s]")
    p.add_argument("--max_dcmd", type=float, nargs=3, default=None, metavar=("DVX", "DVY", "DWZ"),
                   help="largest change of (vx, vy, wz) per push step (0.1 s). Real runs with the goal to a side: full "
                        "forward + full sideways + full turn at once, flipping sideways in one step, tipped the robot")
    p.add_argument("--min_reloc_score", type=float, default=0.6, help="refuse to push below this map match score")
    p.add_argument("--mocap_port", type=int, default=9870)
    p.add_argument("--timeout", type=float, default=50.0, help="episode length used in training [s]")
    p.add_argument("--max_mocap_age", type=float, default=0.2)
    p.add_argument("--lio", type=int, default=None, metavar="PORT",
                   help="robot pose from the LiDAR odometry on PORT (lidar/lio.sh) instead of the leg odometry, from A on")
    p.add_argument("--tags", type=int, default=None, metavar="PORT", help="box and goal from AprilTag detections on PORT")
    p.add_argument("--goal_tag_gain", type=float, default=0.3, help="per GOAL tag sighting: odometry correction, or goal update with --goal_from_tag")
    p.add_argument("--max_tag_err", type=float, default=2.0, help="reject detections with a larger reprojection error [px]")
    p.add_argument("--goal_tag", type=float, nargs=2, default=(0.0, TAG_OFFSET), metavar=("FWD", "LEFT"),
                   help="GOAL floor tag centre in the goal frame [m] (default 0.6 m left of the goal; 0.6 0: on the line past it)")
    p.add_argument("--goal_from_tag", action="store_true",
                   help="the GOAL tag places the goal (--goal is only a first guess): every sighting within --goal_tag_range "
                        "moves the goal to the tag minus --goal_tag; the odometry is not corrected")
    p.add_argument("--look_back", type=float, default=0.5, help="a look backs off at most this far [m]")
    p.add_argument("--goal_tag_range", type=float, default=1.8, help="--goal_from_tag: farthest GOAL tag sighting used [m]")
    p.add_argument("--no_home", action="store_true", help="ignore the HOME tag: the robot starts on its mark (goal frame origin)")
    p.add_argument("--home_tag", type=float, nargs=3, default=(1.2, -0.5, 0.0), metavar=("X", "Y", "YAW"),
                   help="HOME floor tag in the goal frame (yaw of its caption side); sets the odometry before pushing")
    p.add_argument("--cam_tilt", type=float, default=None, help="RealSense tilt [deg] (default go2_deploy.tags.CAM_TILT)")
    p.add_argument("--lid", choices=("center", "corners", "sheet"), default="center", help="lid tags (go2_deploy.tags.lid_tags)")
    p.add_argument("--max_looks", type=int, default=2, help="push-and-look: at most this many back-offs to see the box again")
    p.add_argument("--look_near", type=float, default=0.25, help="first look when the box is believed this close to the goal [m]")
    p.add_argument("--look_blind", type=float, default=1.0, help="... and has not been seen for this long [s]")
    p.add_argument("--pos_tol", type=float, default=None, help="goal position tolerance [m] (default go2_deploy.config.GOAL_POS_TOL)")
    p.add_argument("--yaw_tol", type=float, default=None, help="goal yaw tolerance [deg]; 180 = position only (default config)")
    p.add_argument("--done_readings", type=int, default=3, help="success: this many box tag readings in a row at the goal")
    p.add_argument("--remote", action="store_true")
    p.add_argument("--log", type=str, default=None)
    args = p.parse_args()
    POS_TOL = C.GOAL_POS_TOL if args.pos_tol is None else args.pos_tol
    YAW_TOL = C.GOAL_YAW_TOL if args.yaw_tol is None else math.radians(args.yaw_tol)
    if args.sim:
        ChannelFactoryInitialize(1, "lo")
    else:
        if not args.iface:
            sys.exit("--iface is required on the robot")
        ChannelFactoryInitialize(0, args.iface)
        if input("Area clear, box and goal placed, e-stop at hand? [y/N] ").strip().lower() != "y":
            sys.exit(0)
        release_sport_mode()

    use_mocap = args.sim or args.tags is None  # with tags on the robot there is no ground truth
    mocap = MocapReceiver(args.mocap_port) if use_mocap else None
    tag_rx = TagReceiver(args.tags) if args.tags is not None else None
    lio_rx = LioReceiver(args.lio) if args.lio is not None else None
    lio_used, lio_lost = 0, 0
    box_tags = TG.lid_tags(args.box, args.lid)  # {tag id: its centre (x, y) in the box frame}
    box_tag = sorted(box_tags) if box_tags else None
    if tag_rx is not None and box_tags is None:
        sys.exit(f"no tag is assigned to a {args.box} box (go2_deploy/tags.py BOX_TAGS)")
    tilt = {} if args.cam_tilt is None else {"tilt": math.radians(args.cam_tilt)}
    def limit(cmd, prev):
        """--max_vy, --max_wz, --max_dcmd on the push policy's command (the policy still sees its own raw action)."""
        cmd = np.array(cmd, dtype=np.float64)
        if args.max_vy is not None:
            cmd[1] = np.clip(cmd[1], -args.max_vy, args.max_vy)
        if args.max_wz is not None:
            cmd[2] = np.clip(cmd[2], -args.max_wz, args.max_wz)
        if args.max_dcmd is not None:
            d = np.array(args.max_dcmd)
            cmd[:3] = np.clip(cmd[:3], np.asarray(prev[:3]) - d, np.asarray(prev[:3]) + d)
        return cmd

    if (args.goal is None) == (args.goal_map is None):
        sys.exit("give either --goal or --goal_map")
    if args.goal_map is not None and args.lio is None:
        sys.exit("--goal_map needs --lio")
    # moved by the GOAL tag with --goal_from_tag; with --goal_map it is set when the robot relocalizes
    goal = np.array(args.goal if args.goal is not None else [0.0, 0.0, 0.0], dtype=np.float64)
    reloc_info = ""
    push = PushPolicy(args.push_policy, args.box, goal)
    push.goal = goal
    push.keep_box_yaw = args.keep_box_yaw
    ctrl = Go2Controller(args.policy)
    ctrl.start()
    ctrl.wait_for_state()
    t0 = time.monotonic()
    while (mocap is not None and mocap.get() is None) or (tag_rx is not None and tag_rx.get() is None):
        if time.monotonic() - t0 > 5.0:
            sys.exit("no mocap or tag packets: check the bridge / camera and the ports")
        time.sleep(0.01)
    print("[RUN] LowState and " + ("mocap" if tag_rx is None else "tag detections") + " received", flush=True)

    if not args.remote:
        ctrl.set_mode(STAND)
    t_next, t_policy, t_push, t_done, k = time.monotonic(), None, None, None, 0
    result, prev, log = "aborted", {}, []
    odom = LegOdometry()
    finish, tag_seen = None, 0
    last_tag_seq, box_seen, goal_seen, home_seen = 0, 0, 0, 0
    t_goal_seen = None  # last GOAL tag sighting used (--goal_from_tag)
    t_box_seen, looks, look = None, 0, None  # push-and-look: last box sighting, back-offs done, the one in progress
    box_tag_meas = None  # (x, y, yaw) of the box in the odometry frame from this step's detection
    tag_meas_last = None  # the latest detection of the box tag, for the success check
    tag_recent = []  # (time, x, y, yaw) of the last box tag readings: success needs --done_readings in a row at the goal
    reloc_shown = False  # --goal_map: relocalization result printed while standing
    try:
        while True:
            now = time.monotonic()
            if args.remote:
                b = remote(ctrl.state)[3]
                edge = {n: v and not prev.get(n, False) for n, v in b.items()}
                prev = b
                if b["B"]:
                    ctrl.set_mode(DAMP, "(B on the remote)")
                elif edge["select"]:
                    ctrl.lie_down()
                elif edge["start"] and ctrl.mode == PASSIVE:
                    ctrl.set_mode(STAND)
                elif edge["A"] and ctrl.mode == STAND and ctrl.stand_done() and args.goal_map is not None and lio_rx.reloc() is None:
                    # A before the standing relocalization ended: ignored. Pressed early, the scan matching overlapped the
                    # push start and slowed the tag detector (real runs 2026-12-09: wz up to 2 rad/s, box seen 70 %)
                    print("[RUN] A ignored: still relocalizing in the room map, press A again in a moment", flush=True)
                elif edge["A"] and ctrl.mode == STAND and ctrl.stand_done():
                    ctrl.set_mode(POLICY)
                    t_policy = now
            elif ctrl.mode == STAND and ctrl.stand_done():
                ctrl.set_mode(POLICY)
                t_policy = now
            if args.goal_map is not None and ctrl.mode == STAND and ctrl.stand_done():
                # relocalize standing still, before A: the scan matching loads the Jetson for ~1 s, and done at A it
                # cost the tag detector 15 -> 12 fps in the first seconds of the push (real runs, 2026-12-09)
                if not lio_rx.reloc_asked:
                    lio_rx.request_reloc()
                    print("[RUN] relocalizing in the room map (standing, before A)...", flush=True)
                elif lio_rx.reloc() is not None and not reloc_shown:
                    reloc_shown, a_ = True, lio_rx.reloc()
                    if "error" in a_:
                        print(f"[RUN] relocalization failed: {a_['error']}", flush=True)
                    else:
                        b_ = lio_rx.body_map_pose(a_)
                        g_ = map_goal_to_frame(np.array(args.goal_map), b_)
                        print(f"[RUN] standing at ({b_[0]:.2f}, {b_[1]:.2f}, {math.degrees(b_[2]):.0f} deg) in the map, "
                              f"score {a_['score']:.2f}: goal {math.hypot(g_[0], g_[1]):.2f} m away, "
                              f"{math.degrees(math.atan2(g_[1], g_[0])):+.0f} deg", flush=True)
            if ctrl.mode == DAMP:
                result = "damped: " + ctrl.reason
                break

            s = ctrl.state
            q_s, dq_s = [s.motor_state[i].q for i in range(12)], [s.motor_state[i].dq for i in range(12)]
            quat_s, gyro_s = np.array(s.imu_state.quaternion), np.array(s.imu_state.gyroscope)
            est_xy, est_yaw, est_vel = odom.update(q_s, dq_s, quat_s, gyro_s, s.foot_force, C.POLICY_DT)
            if lio_rx is not None and t_push is not None:
                # LiDAR odometry replaces the leg odometry pose (the velocity still comes from the legs); if it stops,
                # the leg odometry carries on from the last LiDAR pose
                lp = lio_rx.robot_pose() if lio_rx.age() < 0.3 else None
                if lp is not None:
                    est_xy, est_yaw = lp
                    odom.xy, odom.yaw_offset = np.array(lp[0]), None
                    odom.yaw = lp[1]
                    lio_used += 1
                else:
                    lio_lost += 1
            if mocap is not None:
                robot, box, vel_w, age = mocap.get()
            else:  # robot without ground truth: the estimates stand in for it in the log and the result
                last = push.last_seen if push.last_seen is not None else np.zeros(3)
                c_l, s_l = math.cos(last[2] / 2), math.sin(last[2] / 2)
                robot = np.array([est_xy[0], est_xy[1], 0.0, math.cos(est_yaw / 2), 0.0, 0.0, math.sin(est_yaw / 2)])
                box, vel_w, age = np.array([last[0], last[1], args.box[2] / 2, c_l, 0.0, 0.0, s_l]), np.zeros(3), 0.0
            box_xyyaw = np.array([box[0], box[1], yaw_from_quat(box[3:7])])
            e_pos = math.hypot(box[0] - goal[0], box[1] - goal[1])
            e_yaw = box_yaw_error(box_xyyaw[2], goal[2], args.box)
            true_yaw = yaw_from_quat(robot[3:7])
            if (ctrl.mode != POLICY or t_push is None) and tag_rx is None:  # the odometry starts where pushing starts
                odom.set_pose(robot[:2], true_yaw)
            box_est, e_pos_est, e_yaw_est = box_xyyaw, e_pos, e_yaw
            if tag_rx is not None:
                robot_xy, robot_yaw, vel_b = est_xy, est_yaw, est_vel
                seq, tag_age, dets = tag_rx.get()  # box_tag_meas is kept until the next policy step uses it
                if seq != last_tag_seq and tag_age < 0.3:  # a new camera frame
                    last_tag_seq = seq
                    c_e, s_e = math.cos(est_yaw), math.sin(est_yaw)
                    frame_meas = []  # box poses from the lid tags read in this frame
                    for tg in dets:
                        if tg.err_px > args.max_tag_err:
                            continue
                        if tg.id == TG.HOME_TAG and t_push is None and not args.no_home:
                            # before pushing: robot pose in the goal frame from the HOME tag (position and yaw)
                            hx, hy, hyaw = TG.box_pose(tg, quat_s, **tilt)
                            yaw0 = args.home_tag[2] - hyaw
                            c0, s0 = math.cos(yaw0), math.sin(yaw0)
                            odom.set_pose((args.home_tag[0] - c0 * hx + s0 * hy, args.home_tag[1] - s0 * hx - c0 * hy), yaw0)
                            home_seen += 1
                            est_xy, est_yaw = odom.xy.copy(), odom.yaw
                            c_e, s_e = math.cos(est_yaw), math.sin(est_yaw)
                        elif tg.id in box_tags:
                            bx, by, byaw = TG.box_pose(tg, quat_s, offset=box_tags[tg.id], **tilt)
                            frame_meas.append((est_xy[0] + c_e * bx - s_e * by, est_xy[1] + s_e * bx + c_e * by, est_yaw + byaw))
                        elif tg.id == TG.GOAL_TAG and t_push is not None and args.goal_from_tag:
                            # the tag places the goal: goal = tag position (robot pose from the odometry) minus --goal_tag
                            p_t = TG.tag_in_yaw_frame(tg, quat_s, **tilt)[0]
                            if math.hypot(p_t[0], p_t[1]) < args.goal_tag_range:
                                c_g, s_g = math.cos(goal[2]), math.sin(goal[2])
                                meas = np.array((est_xy[0] + c_e * p_t[0] - s_e * p_t[1] - c_g * args.goal_tag[0] + s_g * args.goal_tag[1],
                                                 est_xy[1] + s_e * p_t[0] + c_e * p_t[1] - s_g * args.goal_tag[0] - c_g * args.goal_tag[1]))
                                if goal_seen == 0:
                                    print(f"[RUN] GOAL tag: goal moved from ({goal[0]:.2f}, {goal[1]:.2f}) to ({meas[0]:.2f}, {meas[1]:.2f})", flush=True)
                                goal[:2] = meas if goal_seen == 0 else goal[:2] + args.goal_tag_gain * (meas - goal[:2])
                                goal_seen += 1
                                t_goal_seen = now
                        elif tg.id == TG.GOAL_TAG and t_push is not None:
                            # the GOAL tag sits at a known place in the goal frame: pull the odometry toward it (close
                            # sightings only: far floor tags are seen edge-on and their pose is poor; reject outliers)
                            p_t = TG.tag_in_yaw_frame(tg, quat_s, **tilt)[0]
                            c_g, s_g = math.cos(goal[2]), math.sin(goal[2])
                            tag_xy = (goal[0] + c_g * args.goal_tag[0] - s_g * args.goal_tag[1], goal[1] + s_g * args.goal_tag[0] + c_g * args.goal_tag[1])
                            fix = np.array((tag_xy[0] - c_e * p_t[0] + s_e * p_t[1], tag_xy[1] - s_e * p_t[0] - c_e * p_t[1]))
                            if math.hypot(p_t[0], p_t[1]) < 1.5 and np.linalg.norm(fix - odom.xy) < 0.25:
                                odom.correct_xy(fix, args.goal_tag_gain)
                                goal_seen += 1
                    if frame_meas:
                        m = np.array(frame_meas)
                        yaw0 = m[0, 2]
                        box_tag_meas = np.array([m[:, 0].mean(), m[:, 1].mean(),
                                                 yaw0 + float(np.mean([(a - yaw0 + math.pi) % (2 * math.pi) - math.pi for a in m[:, 2]]))])
                        box_seen += 1
                        t_box_seen = now
                        tag_meas_last = box_tag_meas.copy()
                        tag_recent = (tag_recent + [(now, *box_tag_meas)])[-args.done_readings:]
                        if look is not None and np.linalg.norm(est_xy - look["xy0"]) > 0.1:
                            look["meas"].append(box_tag_meas.copy())
                if push.last_seen is not None:
                    e_pos_est = math.hypot(push.last_seen[0] - goal[0], push.last_seen[1] - goal[1])
                    e_yaw_est = box_yaw_error(push.last_seen[2], goal[2], args.box)
            elif args.odom:
                robot_xy, robot_yaw, vel_b = est_xy, est_yaw, est_vel
                # as on the robot: the box is measured relative to the robot and placed with the estimated pose
                rx, ry = to_yaw_frame(box[:2], robot[:2], true_yaw)
                c_e, s_e = math.cos(est_yaw), math.sin(est_yaw)
                box_est = np.array([est_xy[0] + c_e * rx - s_e * ry, est_xy[1] + s_e * rx + c_e * ry, box_xyyaw[2] - true_yaw + est_yaw])
                e_pos_est = math.hypot(box_est[0] - goal[0], box_est[1] - goal[1])
                e_yaw_est = box_yaw_error(box_est[2], goal[2], args.box)
                if args.tag_correct and t_push is not None and k % round(C.PUSH_DT / C.POLICY_DT) == 0:
                    # simulated floor tag beside the goal: seen in the RealSense floor footprint, relative measurement
                    c_g, s_g = math.cos(goal[2]), math.sin(goal[2])
                    tag = (goal[0] + c_g * args.goal_tag[0] - s_g * args.goal_tag[1], goal[1] + s_g * args.goal_tag[0] + c_g * args.goal_tag[1])
                    tx, ty = to_yaw_frame(tag, robot[:2], true_yaw)
                    if TAG_RANGE[0] < tx < TAG_RANGE[1] and abs(math.atan2(ty, tx)) < TAG_HALF_FOV:
                        tx, ty = tx + np.random.normal(0.0, TAG_NOISE), ty + np.random.normal(0.0, TAG_NOISE)
                        odom.correct_xy((tag[0] - c_e * tx + s_e * ty, tag[1] - s_e * tx - c_e * ty), TAG_GAIN)
                        tag_seen += 1
            else:
                robot_xy, robot_yaw, vel_b = np.array(robot[:2]), true_yaw, quat_rotate_inverse(robot[3:7], vel_w)
            if ctrl.mode == POLICY:
                ready = True
                if args.goal_map is not None and t_push is None:
                    # where am I in the room: ask the LiDAR bridge once (it answers in ~1 s, out of this loop)
                    if not lio_rx.reloc_asked:
                        lio_rx.request_reloc()
                        print("[RUN] relocalizing in the room map...", flush=True)
                    ans = lio_rx.reloc()
                    ready = ans is not None
                    if ans is not None and t_done is None and ("error" in ans or ans["score"] < args.min_reloc_score):
                        result = f"relocalization failed ({ans.get('error', 'score %.2f' % ans.get('score', 0))}): not pushing"
                        print(f"[RUN] {result}", flush=True)
                        t_push, t_done = now, now
                        ready = False
                if t_push is None and ready and now - t_policy > 1.0:  # settle on the nominal posture first
                    t_push = now
                    if args.box_start is not None and push.last_seen is None and box_tag_meas is None:
                        c_r, s_r = math.cos(robot_yaw), math.sin(robot_yaw)
                        fx, ly = args.box_start
                        push.last_seen = np.array([robot_xy[0] + c_r * fx - s_r * ly, robot_xy[1] + s_r * fx + c_r * ly, robot_yaw])
                        box_est = push.last_seen.copy()
                        print(f"[RUN] box not seen: starting from --box_start ({fx:.2f}, {ly:.2f}) in the robot frame", flush=True)
                    if args.goal_map is not None:
                        body = lio_rx.body_map_pose(ans)
                        goal[:] = map_goal_to_frame(np.array(args.goal_map), body)
                        if YAW_TOL >= math.pi:
                            # any final box yaw is fine, but the policy still turns the box to the goal yaw (trained
                            # to +-180 deg): ask for the yaw it has when pushed straight there (box -> goal), as with
                            # --goal 2 0 0 and the box in front. Real run: a 29 deg goal yaw made it turn hard with the
                            # box under its head and it tripped on it
                            # the goal is in the body frame at this step; the box estimate is still in the odometry
                            # frame (reset to the body just below): bring it to the body frame first
                            src = np.zeros(2)
                            if push.last_seen is not None:
                                d, c_r, s_r = box_est[:2] - robot_xy, math.cos(robot_yaw), math.sin(robot_yaw)
                                src = np.array([c_r * d[0] + s_r * d[1], -s_r * d[0] + c_r * d[1]])
                            goal[2] = math.atan2(goal[1] - src[1], goal[0] - src[0])
                        reloc_info = (f", relocalized at ({body[0]:.2f}, {body[1]:.2f}, {math.degrees(body[2]):.0f} deg) "
                                      f"score {ans['score']:.2f}, goal in the start frame ({goal[0]:.2f}, {goal[1]:.2f}, "
                                      f"{math.degrees(goal[2]):.0f} deg)")
                        print(f"[RUN] room map{reloc_info}", flush=True)
                        # the errors of this step were taken to the placeholder goal (0, 0): with no box estimate yet
                        # (box at 0, 0) that read as "at the goal" and ended the push at once
                        e_pos = e_pos_est = math.hypot(box_est[0] - goal[0], box_est[1] - goal[1])
                        e_yaw = e_yaw_est = box_yaw_error(box_est[2], goal[2], args.box)
                    if tag_rx is not None and (args.no_home or home_seen == 0):
                        # the goal frame starts where the push starts: forget the walking done while the robot was
                        # carried, turned or put on its mark before A (it had turned the frame by up to 96 deg)
                        odom.set_pose(np.zeros(2), 0.0)
                        # this step's pose and box readings are still in the old frame (the goal already is in the
                        # new one): move them over, or the first observation puts the goal where the old frame says.
                        # Real run: robot re-placed and turned after START -> goal seen 77 deg off at the first step,
                        # full-speed sideways command, box lost
                        c_o, s_o = math.cos(robot_yaw), math.sin(robot_yaw)

                        def to_new(p):
                            d = np.asarray(p[:2], dtype=np.float64) - robot_xy
                            return np.array([c_o * d[0] + s_o * d[1], -s_o * d[0] + c_o * d[1], wrap(p[2] - robot_yaw)])
                        if box_tag_meas is not None:
                            box_tag_meas = to_new(box_tag_meas)
                        if push.last_seen is not None:
                            push.last_seen = to_new(push.last_seen)
                        robot_xy, robot_yaw = np.zeros(2), 0.0
                    if lio_rx is not None:
                        print(f"[RUN] LiDAR odometry {'on' if lio_rx.reset() else 'NOT AVAILABLE (leg odometry)'}"
                              f" (last pose {lio_rx.age():.2f} s ago)", flush=True)
                    print("[RUN] pushing", flush=True)
                est_done = e_pos_est < POS_TOL and abs(e_yaw_est) < YAW_TOL
                if tag_rx is not None and t_push is not None and t_done is None and push.last_seen is not None:
                    # push and look: a blind estimate is checked by backing off until the lid tag is read again, once
                    # when the box is believed close to the goal and once when it is believed there (--max_looks)
                    blind_for = now - t_box_seen if t_box_seen is not None else 1e9
                    # --goal_from_tag: success needs the GOAL tag seen in the last second, so that the box and the goal
                    # are measured from nearly the same odometry pose (the drift between them cancels); pushing, the
                    # camera sees little past the box, so look (back off, stand up: a farther view) first
                    need_tag = (args.goal_from_tag and (t_goal_seen is None or now - t_goal_seen > 1.0)
                                and looks < args.max_looks)
                    if look is None and looks < args.max_looks and (
                            (est_done and (blind_for > 0.3 or need_tag))
                            or (looks == 0 and args.max_looks > 1 and e_pos_est < args.look_near and blind_for > args.look_blind)):
                        look = {"t0": now, "xy0": est_xy.copy(), "meas": [], "why": "at goal" if est_done else "near goal",
                                "goal_seen0": goal_seen}
                        looks += 1
                        print(f"[RUN] look {looks} ({look['why']}, blind {blind_for:.1f} s)", flush=True)
                    if look is not None:
                        if (len(look["meas"]) >= 3 and (goal_seen > look["goal_seen0"] or not need_tag)) or now - look["t0"] > 4.0:
                            if look["meas"]:
                                m = np.array(look["meas"])
                                yaw0 = m[0, 2]
                                yaw_m = yaw0 + float(np.mean([(a - yaw0 + math.pi) % (2 * math.pi) - math.pi for a in m[:, 2]]))
                                push.last_seen = np.array([m[:, 0].mean(), m[:, 1].mean(), yaw_m])
                                push.attached, push.time_since_seen = False, 0.0
                                e_pos_est = math.hypot(push.last_seen[0] - goal[0], push.last_seen[1] - goal[1])
                                e_yaw_est = box_yaw_error(push.last_seen[2], goal[2], args.box)
                                est_done = e_pos_est < POS_TOL and abs(e_yaw_est) < YAW_TOL
                            print(f"[RUN] look {looks} done: {len(look['meas'])} readings, estimate {100 * e_pos_est:.1f} cm "
                                  f"{math.degrees(e_yaw_est):+.1f} deg -> {'goal' if est_done else 'push again'}", flush=True)
                            look = None
                            if est_done:  # confirmed: the success check below ends the push
                                t_box_seen = now
                        else:
                            # stand up (camera higher) and back off, at most --look_back m (then stand still and look)
                            back = np.linalg.norm(est_xy - look["xy0"]) < args.look_back
                            ctrl.set_command([-0.3 if back else 0.0, 0.0, 0.0, C.NOMINAL_HEIGHT, 0.0])
                    # success only on a fresh reading of the lid tag, judged on that reading itself: the estimate may
                    # still be a covered box carried with the head (it turns with the robot while the box stays put)
                    fresh = t_box_seen is not None and now - t_box_seen <= 0.3 and tag_meas_last is not None
                    if fresh:  # the last --done_readings readings, all within 1 s, all at the goal (one bad reading is not enough)
                        tag_done = len(tag_recent) >= args.done_readings and now - tag_recent[0][0] < 1.0 and all(
                            math.hypot(r[1] - goal[0], r[2] - goal[1]) < POS_TOL
                            and abs(box_yaw_error(r[3], goal[2], args.box)) < YAW_TOL for r in tag_recent)
                    est_done = look is None and fresh and tag_done and not need_tag
                if t_push is not None and t_done is None:
                    if est_done if tag_rx is not None else (e_pos_est < POS_TOL and abs(e_yaw_est) < YAW_TOL):
                        label = "true error" if mocap is not None else "estimated error"
                        result = f"success in {now - t_push:.1f} s ({label} {100 * e_pos:.1f} cm, {math.degrees(e_yaw):+.1f} deg)"
                        t_done = now
                        finish, box_at_goal = FinishSequence(ctrl.command[3:], robot_xy), box_xyyaw.copy()
                    elif now - t_push > args.timeout:
                        result = f"time out (error {100 * e_pos:.1f} cm, {math.degrees(e_yaw):+.1f} deg)"
                        t_done = now
                    elif age > args.max_mocap_age:
                        result = f"mocap lost ({1000 * age:.0f} ms)"
                        t_done = now
                    elif tag_rx is not None and tag_rx.get()[1] > 1.0:
                        result = "camera lost (no tag packets for 1 s)"
                        t_done = now
                    elif look is not None:
                        pass  # backing off to look: the policy waits
                    elif tag_rx is not None and push.last_seen is None and box_tag_meas is None:
                        if now - t_push > 10.0:
                            result = f"box tag {box_tag} never seen"
                            t_done = now
                    elif k % round(C.PUSH_DT / C.POLICY_DT) == 0 and tag_rx is not None:
                        _, _, _, _, gyro, quat = ctrl._read()
                        # covered as in training (3k): the box is at the head and its tag was not read
                        ref = box_tag_meas if box_tag_meas is not None else push.last_seen
                        _, near = camera_model(robot_xy, robot_yaw, 0.0, np.array([ref[0], ref[1], args.box[2] / 2]), ref[2],
                                               args.box, top_view=False)
                        covered = near and box_tag_meas is None
                        obs = push.observation(robot_xy, robot_yaw, box_tag_meas, covered and box_tag_meas is None,
                                               vel_b, gyro, projected_gravity(quat))
                        seen, box_tag_meas = box_tag_meas is not None, None
                        ctrl.set_command(limit(push(obs), ctrl.command))
                        log.append(dict(t=now - t_push, wall=time.time(), obs=obs, raw=push.last_action.copy(), cmd=ctrl.command.copy(),
                                        robot=robot, box=box, e_pos=e_pos, e_yaw=e_yaw, odom_xy=est_xy, odom_yaw=est_yaw,
                                        odom_vel=est_vel, true_vel=quat_rotate_inverse(robot[3:7], vel_w), stance=odom.n_stance,
                                        box_est=push.last_seen.copy(), seen=seen, covered=covered,
                                        goal_seen=goal_seen, goal=goal.copy()))
                    elif k % round(C.PUSH_DT / C.POLICY_DT) == 0:
                        _, _, _, _, gyro, quat = ctrl._read()
                        # simulated perception: true box pose through the training camera model
                        cam_z = robot[2] + (quat_to_matrix(robot[3:7]) @ np.array([C.CAM_X, 0.0, C.CAM_Z]))[2]
                        visible, covered = camera_model(robot[:2], true_yaw, cam_z, box[:3], box_xyyaw[2], args.box)
                        first = push.last_seen is None
                        obs = push.observation(robot_xy, robot_yaw, box_est if visible or first else None, covered,
                                               vel_b, gyro, projected_gravity(quat))
                        ctrl.set_command(limit(push(obs), ctrl.command))
                        log.append(dict(t=now - t_push, wall=time.time(), obs=obs, raw=push.last_action.copy(), cmd=ctrl.command.copy(),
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
        if tag_rx is not None:
            result += f"; box tag seen {box_seen} times, GOAL tag {goal_seen}, HOME tag {home_seen}, looks {looks}"
            if args.goal_from_tag:
                result += f", goal ({goal[0]:.2f}, {goal[1]:.2f})"
            if lio_rx is not None:
                result += f", LiDAR pose {100 * lio_used / max(1, lio_used + lio_lost):.0f}% of steps" + reloc_info
        print(f"[RESULT] {result}", flush=True)
        ctrl.finish()
        if args.log:
            ctrl.save_log(args.log)
            np.savez_compressed(args.log.replace(".npz", "") + ".push.npz", result=result,
                                **{n: np.array([r[n] for r in log]) for n in (log[0] if log else {})})
            print(f"[RUN] log {args.log}")


if __name__ == "__main__":
    main()
