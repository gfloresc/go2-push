"""Constants shared by the deployment code. Values come from the training configs
(``policies/locomotion/env.yaml`` and ``policies/push_3d/env.yaml``); see
``docs/despliegue_locomocion_go2_edu.md``."""

import numpy as np

# unitree_sdk2 / LowCmd motor order (also the MuJoCo actuator order)
SDK_JOINTS = ["FR_hip", "FR_thigh", "FR_calf", "FL_hip", "FL_thigh", "FL_calf",
              "RR_hip", "RR_thigh", "RR_calf", "RL_hip", "RL_thigh", "RL_calf"]
# policy order (GO2_JOINT_ORDER in flat_env_cfg.py)
POLICY_JOINTS = ["FL_hip", "FL_thigh", "FL_calf", "FR_hip", "FR_thigh", "FR_calf",
                 "RL_hip", "RL_thigh", "RL_calf", "RR_hip", "RR_thigh", "RR_calf"]
SDK_TO_POLICY = np.array([SDK_JOINTS.index(j) for j in POLICY_JOINTS])  # x_pol = x_sdk[SDK_TO_POLICY]
POLICY_TO_SDK = np.array([POLICY_JOINTS.index(j) for j in SDK_JOINTS])  # x_sdk = x_pol[POLICY_TO_SDK]

Q_DEFAULT = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5])  # policy order
ACTION_SCALE = 0.25
KP, KD = 25.0, 0.5
POLICY_DT = 0.02  # 50 Hz

# hardware joint limits (unitree_mujoco go2.xml), policy order
_HIP, _FTHIGH, _RTHIGH, _CALF = (-1.0472, 1.0472), (-1.5708, 3.4907), (-0.5236, 4.5379), (-2.7227, -0.83776)
Q_LIMITS = np.array([_HIP, _FTHIGH, _CALF, _HIP, _FTHIGH, _CALF, _HIP, _RTHIGH, _CALF, _HIP, _RTHIGH, _CALF])

# command (vx, vy, wz, h, pitch) limits used in training (LocomotionPolicyActionCfg)
NOMINAL_HEIGHT = 0.27
HEIGHT_RANGE = (0.136, 0.379)
LIN_VEL_X, LIN_VEL_Y, ANG_VEL_Z = (-0.5, 1.0), (-0.5, 0.5), (-1.0, 1.0)
FULL_SPEED_SLACK, MIN_YAW_SCALE = 0.025, 0.3
LIMITS = dict(hip_x=0.1934, hip_z=0.0095, foot_radius=0.0228, leg_min=0.123, leg_max=0.366,
              trunk_half_length=0.1881, trunk_half_height=0.057, ground_clearance=0.02,
              head_points=((0.293, -0.06, 0.047),), head_clearance=0.02)

# pushing policy (policies/push_3h): 10 Hz, raw action in [-1, 1]^5 mapped affinely to these ranges
PUSH_DT = 0.1
PUSH_HIST = 5  # 0.5 s of history in the observation
PUSH_ACTION_RANGES = np.array([(-0.3, 0.6), (-0.3, 0.3), (-1.0, 1.0), (0.14, 0.38), (-0.2, 0.6)])
# camera model used in training (perceived_box_pose, stage 3h): horizontal half FOV, range, memory,
# RealSense position in the base frame (HEAD_FRONT_X - 0.127, 0.18), blind distance (middle of the training
# range 0.12-0.30) and top-view margin
CAM_HALF_FOV, CAM_RANGE, MAX_UNSEEN_TIME = np.radians(60.0), 3.0, 3.0
CAM_X, CAM_Z, CAM_BLIND_DIST, CAM_TOP_MARGIN = 0.213, 0.18, 0.21, 0.04
# after the goal (go2_deploy.push.FinishSequence)
FINISH_BRAKE_S, FINISH_BACK_SPEED, FINISH_BACK_DIST, FINISH_BACK_MAX_S, FINISH_SETTLE_S = 1.0, 0.3, 0.40, 3.0, 0.3
FINISH_RISE_S = 1.0  # height and pitch ramp back to nominal (a step shook the legs on the real robot)
# success tolerances of the evaluation
GOAL_POS_TOL, GOAL_YAW_TOL = 0.10, np.radians(8.0)


def ort_options():
    """One ONNX Runtime thread: the policies are tiny (~0.06 ms on the Jetson), and the default thread pool pins
    threads to cores that are offline on the Jetson (affinity errors) and spins, taking CPU from the control loop."""
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    o.inter_op_num_threads = 1
    return o
