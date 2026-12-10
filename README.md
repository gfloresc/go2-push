<div align="center">

# HeadPush

### Sim-to-Real Reinforcement Learning for Animal-Inspired Quadruped Manipulation

**Gerardo Flores**<sup>1</sup> &nbsp;·&nbsp; **Abraham Rodríguez-Mata**<sup>2</sup>

<sup>1</sup> RAPTOR Lab, Texas A&M International University &nbsp;&nbsp; <sup>2</sup> Tecnológico Nacional de México / IT Chihuahua

[![Video](https://img.shields.io/badge/Video-YouTube-c4302b?logo=youtube&logoColor=white)](https://youtu.be/b5NFDSQmg8I)
[![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-3.0-76b900?logo=nvidia&logoColor=white)](https://isaac-sim.github.io/IsaacLab/)
[![MuJoCo](https://img.shields.io/badge/sim2sim-MuJoCo-1f6feb)](https://mujoco.org/)
[![License](https://img.shields.io/badge/License-BSD--3--Clause-555)](LICENSE)

<a href="https://youtu.be/b5NFDSQmg8I"><img src="docs/readme/teaser.jpg" width="85%" alt="HeadPush video: click to watch on YouTube"></a>

*Click the image to watch the 3-minute video.*

</div>

---

A dog moves a ball by nudging it with its nose. **HeadPush** teaches a Unitree Go2 quadruped to do the same with
boxes: it pushes them to a goal position and heading **using only its head**, with no arm, gripper or tool. The policy is trained
entirely in simulation and runs on the real robot without any fine-tuning.

<div align="center">
<img src="docs/readme/real_push.gif" width="60%" alt="Real Go2 pushing a box to the goal with its head">
<br><em>Real robot, 2× speed. The policy sees the box only through AprilTags read by the head camera.</em>
</div>

## Highlights

- **Manipulation without an arm.** A legged robot can move objects with its own body, avoiding the weight, cost and power of a manipulator.
- **Hierarchical control.** A *push policy* (10 Hz) decides how the body should move, and a frozen *locomotion policy* (50 Hz) turns that into joint targets for a PD loop.
- **Only what the robot can measure.** The policy sees the box pose from tags read by the onboard camera, its own pose from LiDAR, and its velocity. When the box leaves the field of view, as it does at contact, its last pose is carried forward with odometry.
- **Zero-shot sim-to-real.** It is trained with PPO in Isaac Lab over thousands of randomized worlds, checked in MuJoCo with the exact deployment code, and copied to the robot unchanged.

## Method

<div align="center">
<img src="docs/readme/method.jpg" width="95%" alt="Observation, policies and training objective">
</div>

| Layer | Rate | Input | Output |
|---|---|---|---|
| Push policy $\pi_\theta$ | 10 Hz | box pose estimate and in-view flag, goal pose, body velocity, gravity, last commands (83) | body command $(v_x, v_y, \omega_z, h, \theta)$ |
| Locomotion policy $\pi_\text{loco}$ | 50 Hz | proprioception + body command | 12 joint targets |
| PD loop | 200 Hz | joint targets | motor torques |

The reward pays for moving the box toward the goal and for keeping it in front of the head. It penalizes touching the box with
the trunk or legs, letting it slip sideways, and jerky commands. Box size, mass (0.15–5 kg), friction, center of mass, tag
detection failures, noise and latency change every episode.

<div align="center">
<img src="docs/readme/training.jpg" width="70%" alt="Training in Isaac Lab">
<br><em>Isaac Lab, 2048 robots in parallel: first walking on command (top), then pushing (bottom).</em>
</div>

## Results

<div align="center">
<img src="docs/readme/sim_vs_real.jpg" width="95%" alt="MuJoCo with the deployment code next to the real robot">
<br><em>The same code in MuJoCo (left, rendered camera with the same tag detector) and on the real Go2 (right).</em>
</div>

<br>

**From simulation to the robot:** push policy 3n, 23 × 23 × 9 cm box, a 2 m push, nothing retuned between rows.

| Where | Trials | Success | Final error |
|---|:---:|:---:|:---:|
| Isaac Lab, ideal box detection | 960 | 99.7 % | 7.6 cm (median) |
| Isaac Lab, tag failures measured on the robot | 960 | 97.3 % | 7.3 cm (median) |
| MuJoCo, deployment code and rendered camera | 4 | 4/4 | 2.6–9.9 cm |
| **Real Go2**, seven trials in a row | 7 | **7/7** | 7 cm (mean) |

**Harder tests on the real robot:** push policy 3r, one checkpoint for every trial.

| Test | Success |
|---|:---:|
| Goals to the side (10° to 39°), picked on a LiDAR map of the room | 8/10 |
| Box out of view at the start: the robot turns, finds it in about 1 s, and pushes | 2/2 |
| Bigger box, 52 × 31 × 21 cm | 3/3 |
| Wicker basket whose size is never given to the robot | 2/3 |
| **Total** | **15/18** |

Success means the box ends within 10 cm of the goal, confirmed by three consecutive onboard tag readings.

## Hardware

| Component | Details |
|---|---|
| Robot | Unitree Go2 EDU, low-level joint control through `unitree_sdk2` |
| Box perception | Intel RealSense D435i on the head, AprilTag 36h11 on the box |
| Localization | Livox Mid-360 with FAST-LIO2 odometry and relocalization on a room map |
| Compute | NVIDIA Jetson Orin NX, onboard: perception, both policies and the control loop |

Everything that runs on the robot is our own code. Only the motor drivers come from Unitree.

## Repository

```
src/go2_push/tasks/locomotion   Isaac Lab task: command-following locomotion with height and pitch
src/go2_push/tasks/push         Isaac Lab task: head pushing (Go2Push-Push*-Flat-v0 variants)
policies/                       exported locomotion and push policies (.pt / .onnx); push 3n and 3r ran the real tests
deploy/                         robot and MuJoCo deployment: controller, ONNX inference, tag detector, LiDAR, Jetson scripts
scripts/                        evaluation, policy export, demo videos and the paper video
docs/                           AprilTag sheets, sensor measurements, experiment plans and results
```

## Getting started

The project is an Isaac Lab 3.0 extension managed with [uv](https://docs.astral.sh/uv/). It uses the Newton backend, so
Isaac Sim is not required.

```bash
uv sync                                    # create the environment (edit [tool.uv.sources] if Isaac Lab lives elsewhere)
uv run isaaclab list_envs                  # list the Go2Push-* tasks
```

**Train** headless. Locomotion first, then pushing on top of the frozen locomotion policy:

```bash
uv run --extra rsl-rl isaaclab train --task Go2Push-Loco-Flat-Stance-v0 --num_envs 4096
uv run --extra rsl-rl isaaclab train --task Go2Push-PushSmooth-Flat-v0  --num_envs 2048
```

**Export** a push policy for deployment:

```bash
uv run --extra rsl-rl python scripts/export_push_policy.py <run>/model.pt policies/<name> --num_obs 83
```

**Sim-to-sim** in MuJoCo with the same code that runs on the robot, then **deploy** on the Go2 EDU. Both are covered step by
step in [`deploy/README.md`](deploy/README.md).

## Citation

The paper is in preparation. Until then, please cite the video:

```bibtex
@misc{flores2026headpush,
  title        = {HeadPush: Sim-to-Real Reinforcement Learning for Animal-Inspired Quadruped Manipulation},
  author       = {Flores, Gerardo and Rodr{\'i}guez-Mata, Abraham},
  year         = {2026},
  howpublished = {\url{https://youtu.be/b5NFDSQmg8I}}
}
```

## License

BSD-3-Clause. See [LICENSE](LICENSE).
