# Copyright (c) 2026, Gerardo Flores (RAPTOR Lab, TAMIU).
# SPDX-License-Identifier: BSD-3-Clause

"""Perception model, privileged observations, rewards and curriculum for box pushing."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from .scene_terms import box_goal_distance, box_sizes

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


def _robot_yaw_frame(env, robot_cfg=SceneEntityCfg("robot")):
    robot = env.scene[robot_cfg.name]
    return robot.data.root_pos_w.torch, math_utils.yaw_quat(robot.data.root_quat_w.torch)


def _yaw(q: torch.Tensor) -> torch.Tensor:
    return math_utils.euler_xyz_from_quat(q)[2]


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def box_yaw_error(env: ManagerBasedEnv, command_name: str = "box_goal", box_cfg=SceneEntityCfg("box")) -> torch.Tensor:
    """Box-to-goal yaw error [rad] with the box symmetry: 180 deg (90 deg for square footprints)."""
    box = env.scene[box_cfg.name]
    goal_yaw = env.command_manager.get_term(command_name).goal_yaw
    err = wrap(_yaw(box.data.root_quat_w.torch) - goal_yaw)
    sizes = env.command_manager.get_term(command_name).box_size
    period = torch.where((sizes[:, 0] - sizes[:, 1]).abs() < 1e-3, math.pi / 2, math.pi)
    return torch.remainder(err + period / 2, period) - period / 2


# Robot bodies in the box contact sensors: the head pushes, the rest must not touch the box
BOX_PUSH_PARTS = ["Head_upper", "Head_lower"]
BOX_BODY_PARTS = ["base", "FL_thigh", "FR_thigh", "FL_calf", "FR_calf", "FL_foot", "FR_foot"]

# -- perception ------------------------------------------------------------------------------------


class perceived_box_pose(ManagerTermBase):
    """Box pose as the robot's camera would report it.

    Output: ``(x, y, cos dyaw, sin dyaw, visible, time_since_seen)`` in the robot yaw frame. While
    the box is inside the horizontal field of view and range, the pose is measured with Gaussian
    noise and a random 0-1 step (0-100 ms) delay. Outside, the last measured pose is kept in the
    world frame (as odometry would propagate it) with a slow random-walk drift.

    Blind contact (``blind_dist_range`` set): the camera is on the face of the head, so a box closer
    than the blind distance (camera to box footprint) covers it and is not measured. A box that
    covers the camera is assumed to travel with the head: its last measured pose is kept fixed in
    the robot yaw frame until it is seen again (also if it then leaves the field of view). The blind distance is
    fixed per env, spread over the range. The camera-covered state is stored in
    ``env.box_camera_occluded`` for :func:`box_camera_occluded`.

    Top view (``top_view_margin`` set): a close box whose top face is at least that far below the
    camera (camera at ``(camera_x, 0, camera_z)`` in the base frame) does not cover it, and is
    measured from a tag on its top with ``top_noise_scale`` times the noise.

    Real camera (``cam_tilt`` set, stage 3k): the box is seen only when its lid tag would be read by the RealSense
    RGB camera on the cage: the four corners of a ``2 * tag_half`` tag at the lid centre project inside the image
    (``tan_half_h`` x ``tan_half_v``, camera at ``(camera_x, cam_y, camera_z)`` pitched down by ``cam_tilt`` plus a
    per-env offset within +-``cam_tilt_spread``), none falls where the head hides the image (``head_uv``: u range
    and v above which, in normalized image coordinates), the lid faces the camera and the tag is within
    ``max_tag_dist``. This replaces the horizontal field of view and the top view; a box at the head that is not
    seen is covered (blind contact).

    Detection failures (``det_fail`` set, stage 3p): a tag that the geometry says is read is read only with a
    probability measured on the real robot (deploy recordings 2026-12-08, 10 ms exposure): ``base``, times a factor
    that grows from ``edge[0]`` at the image border to 1 at ``edge[1]`` px in, times a factor for large (close) tags
    interpolated over ``size`` ((px, factor) points), times a motion-blur factor ``exp(-(wz / w0)^2)`` on the body
    yaw rate, shared by all tags of a step (blur spoils the whole image), with ``w0`` fixed per env in ``motion_w0``.
    Pixels use the focal length ``focal``. The random draws are shared by every instance of the term in a step.
    """

    def __init__(self, cfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        n, dev = env.num_envs, env.device
        self.last_seen_w = torch.zeros(n, 3, device=dev)  # x, y, yaw of the last measurement
        self.prev_meas_w = torch.zeros(n, 3, device=dev)
        self.time_since_seen = torch.full((n,), cfg.params.get("max_unseen_time", 3.0), device=dev)
        self.initialized = torch.zeros(n, dtype=torch.bool, device=dev)
        self.attached = torch.zeros(n, dtype=torch.bool, device=dev)
        self.attached_rel = torch.zeros(n, 3, device=dev)  # x, y, dyaw in the robot yaw frame
        lo, hi = cfg.params.get("blind_dist_range") or (0.0, 0.0)
        # deterministic spread over the envs, identical for every instance of the term
        frac = torch.remainder(torch.arange(n, device=dev, dtype=torch.float32) * 0.6180339887, 1.0)
        self.blind_dist = lo + (hi - lo) * frac
        # per-env camera tilt offset (calibration error), another deterministic spread
        self.tilt_frac = 2.0 * torch.remainder(torch.arange(n, device=dev, dtype=torch.float32) * 0.7548776662, 1.0) - 1.0
        # per-env motion-blur scale for det_fail (exposure, light), a third deterministic spread
        self.blur_frac = torch.remainder(torch.arange(n, device=dev, dtype=torch.float32) * 0.5698402910, 1.0)
        env.box_camera_occluded = torch.zeros(n, device=dev)
        env.box_time_since_seen = self.time_since_seen.clone()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.initialized[ids] = False
        self.attached[ids] = False
        self.time_since_seen[ids] = self.cfg.params.get("max_unseen_time", 3.0)

    def __call__(
        self,
        env: ManagerBasedEnv,
        half_fov: float = math.radians(60),
        max_range: float = 3.0,
        pos_noise: float = 0.02,
        yaw_noise: float = math.radians(3),
        delay_prob: float = 0.5,
        drift_per_s: float = 0.02,
        max_unseen_time: float = 3.0,
        blind_dist_range: tuple[float, float] | None = None,
        camera_x: float = 0.33,
        camera_z: float = 0.02,
        top_view_margin: float | None = None,
        top_noise_scale: float = 1.5,
        cam_tilt: float | None = None,
        cam_tilt_spread: float = math.radians(3.0),
        cam_y: float = 0.03,
        tan_half_h: float = 0.696,
        tan_half_v: float = 0.391,
        head_uv: tuple[float, float, float] = (0.04, 0.40, 0.24),
        tag_half: float = 0.06,
        max_tag_dist: float = 1.7,
        tag_inset: float | None = None,
        sizes: tuple | None = None,
        det_fail: dict | None = None,
        box_cfg: SceneEntityCfg = SceneEntityCfg("box"),
    ) -> torch.Tensor:
        box = env.scene[box_cfg.name]
        pos, yaw_q = _robot_yaw_frame(env)
        true_w = torch.cat([box.data.root_pos_w.torch[:, :2], _yaw(box.data.root_quat_w.torch).unsqueeze(1)], dim=1)
        rel = math_utils.quat_apply_inverse(yaw_q, box.data.root_pos_w.torch - pos)
        dist = rel[:, :2].norm(dim=1)
        visible = (rel[:, 0] > 0.0) & (torch.atan2(rel[:, 1], rel[:, 0]).abs() < half_fov) & (dist < max_range)
        real_cam = cam_tilt is not None
        if real_cam:
            visible = self._tag_in_image(env, box, sizes, camera_x, cam_y, camera_z, cam_tilt + cam_tilt_spread * self.tilt_frac,
                                         tan_half_h, tan_half_v, head_uv, tag_half, max_tag_dist, tag_inset,
                                         self._read_prob(env, det_fail) if det_fail is not None else None)
        blind = blind_dist_range is not None
        if blind:
            # distance from the camera (head face) to the box footprint, in the box frame
            box_yaw_r = wrap(true_w[:, 2] - _yaw(yaw_q))
            cx, cy = camera_x - rel[:, 0], -rel[:, 1]
            c, s_ = torch.cos(box_yaw_r), torch.sin(box_yaw_r)
            half = 0.5 * box_sizes(env, sizes)[:, :2]
            p = torch.stack([c * cx + s_ * cy, -s_ * cx + c * cy], dim=1).abs() - half
            cam_dist = p.clamp_min(0.0).norm(dim=1)
            covered = (cam_dist < self.blind_dist) & (rel[:, 0] > camera_x)
            if real_cam:
                covered &= ~visible  # at the head and its tag not read
            elif top_view_margin is not None:
                robot = env.scene["robot"]
                cam_b = torch.tensor([[camera_x, 0.0, camera_z]], device=env.device).expand(env.num_envs, 3)
                cam_z = (robot.data.root_pos_w.torch + math_utils.quat_apply(robot.data.root_quat_w.torch, cam_b))[:, 2]
                box_top = box.data.root_pos_w.torch[:, 2] + 0.5 * box_sizes(env, sizes)[:, 2]
                top_view = covered & (cam_z - box_top > top_view_margin)
                covered &= ~top_view
            env.box_camera_occluded = covered.float()
            visible &= ~covered
        # noisy measurement; with some probability the previous one (one step of latency)
        meas = true_w.clone()
        meas[:, :2] += pos_noise * torch.randn_like(meas[:, :2])
        meas[:, 2] += yaw_noise * torch.randn_like(meas[:, 2])
        if blind and top_view_margin is not None and not real_cam:
            extra = (top_noise_scale - 1.0) * top_view.float()
            meas[:, :2] += extra.unsqueeze(1) * pos_noise * torch.randn_like(meas[:, :2])
            meas[:, 2] += extra * yaw_noise * torch.randn_like(meas[:, 2])
        late = (torch.rand_like(dist) < delay_prob) & self.initialized
        reported = torch.where(late.unsqueeze(1), self.prev_meas_w, meas)
        self.prev_meas_w = meas
        # never-seen boxes start at their true pose (the episode starts after a quick look around)
        fresh = ~self.initialized
        self.last_seen_w = torch.where(fresh.unsqueeze(1), true_w, self.last_seen_w)
        self.initialized[:] = True
        self.last_seen_w = torch.where(visible.unsqueeze(1), reported, self.last_seen_w)
        dt = env.step_dt
        robot_yaw = _yaw(yaw_q)
        if blind:
            # a box lost right in front of the camera travels with the head
            cr, sr = torch.cos(robot_yaw), torch.sin(robot_yaw)
            d = self.last_seen_w[:, :2] - pos[:, :2]
            rel_seen = torch.stack([cr * d[:, 0] + sr * d[:, 1], -sr * d[:, 0] + cr * d[:, 1],
                                    wrap(self.last_seen_w[:, 2] - robot_yaw)], dim=1)
            attach = covered & ~self.attached
            self.attached_rel = torch.where(attach.unsqueeze(1), rel_seen, self.attached_rel)
            self.attached = (self.attached | attach) & ~visible
            ar = self.attached_rel
            carried = torch.stack([pos[:, 0] + cr * ar[:, 0] - sr * ar[:, 1], pos[:, 1] + sr * ar[:, 0] + cr * ar[:, 1],
                                   wrap(robot_yaw + ar[:, 2])], dim=1)
            self.last_seen_w = torch.where(self.attached.unsqueeze(1), carried, self.last_seen_w)
        drift = drift_per_s * math.sqrt(dt) * torch.randn_like(self.last_seen_w[:, :2])
        self.last_seen_w[:, :2] += drift * (~visible & ~self.attached).unsqueeze(1)
        self.time_since_seen = torch.where(visible, torch.zeros_like(dist), (self.time_since_seen + dt).clamp(max=max_unseen_time))
        env.box_time_since_seen = self.time_since_seen  # for box_at_goal(seen_within=...)
        # express in the robot yaw frame
        p = torch.cat([self.last_seen_w[:, :2], torch.zeros_like(dist).unsqueeze(1)], dim=1)
        rel_m = math_utils.quat_apply_inverse(yaw_q, p - torch.cat([pos[:, :2], torch.zeros_like(dist).unsqueeze(1)], dim=1))
        dyaw = wrap(self.last_seen_w[:, 2] - _yaw(yaw_q))
        return torch.stack(
            [rel_m[:, 0], rel_m[:, 1], torch.cos(dyaw), torch.sin(dyaw), visible.float(), self.time_since_seen / max_unseen_time],
            dim=1,
        )


    def _read_prob(self, env, det_fail):
        """For :meth:`_tag_in_image`: per tag read probability from its edge margin and size [px], and the draws."""
        n, dev = env.num_envs, env.device
        if getattr(env, "_det_draw_step", None) != env.common_step_counter or env._det_draw.shape[0] != n:
            env._det_draw_step = env.common_step_counter
            env._det_draw = torch.rand(n, 5, device=dev)  # motion, then one per tag
        draw = env._det_draw
        focal = det_fail.get("focal", 920.0)
        base = det_fail.get("base", 0.95)
        e0, e1 = det_fail.get("edge", (0.4, 200.0))
        pts = det_fail.get("size", ((110.0, 1.0), (140.0, 0.65), (200.0, 0.6), (260.0, 0.1)))
        lo, hi = det_fail.get("motion_w0", (0.9, 2.0))
        w0 = lo + (hi - lo) * self.blur_frac
        wz = env.scene["robot"].data.root_ang_vel_b.torch[:, 2]
        blur_ok = draw[:, 0] < torch.exp(-(wz / w0) ** 2)

        def prob(margin, side):
            m_px, s_px = focal * margin, focal * side
            p = base * (e0 + (1.0 - e0) * (m_px / e1).clamp(0.0, 1.0))
            f = torch.full_like(s_px, pts[0][1])
            for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
                f = torch.where(s_px > x0, y0 + (y1 - y0) * ((s_px - x0) / (x1 - x0)).clamp(0.0, 1.0), f)
            return p * f

        return dict(prob=prob, draw=draw[:, 1:], blur_ok=blur_ok)

    @staticmethod
    def _tag_in_image(env, box, sizes, cam_x, cam_y, cam_z, tilt, tan_h, tan_v, head_uv, tag_half, max_dist, inset=None,
                      fail=None):
        """Whether the RealSense reads a lid tag: per env, ``tilt`` [rad] is a tensor.

        ``inset`` None: one tag at the lid centre. Otherwise (stage 3m) four tags, one per lid corner, their centres
        ``inset`` [m] in from both lid edges (at the centre for lids too small for them); any one read is enough.
        ``fail`` (from :meth:`_read_prob`): random detection failures on top of the geometry.
        """
        if inset is not None:
            half = 0.5 * box_sizes(env, sizes)[:, :2]
            off = (half - inset).clamp_min(0.0)
            offsets = [(sx * off[:, 0], sy * off[:, 1]) for sx, sy in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0))]
        else:
            offsets = [None]
        seen = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for k, o in enumerate(offsets):
            ok, margin, side = perceived_box_pose._one_tag(env, box, sizes, cam_x, cam_y, cam_z, tilt, tan_h, tan_v,
                                                           head_uv, tag_half, max_dist, o)
            if fail is not None:
                ok &= fail["draw"][:, k] < fail["prob"](margin, side)
            seen |= ok
        if fail is not None:
            seen &= fail["blur_ok"]
        return seen

    @staticmethod
    def _one_tag(env, box, sizes, cam_x, cam_y, cam_z, tilt, tan_h, tan_v, head_uv, tag_half, max_dist, offset):
        """One lid tag read by the geometry: its centre at ``offset`` (x, y tensors in the box frame, None = lid centre).

        Returns (read, margin to the image border, mean side length), the last two in normalized image units.
        """
        robot = env.scene["robot"]
        n = env.num_envs
        size = box_sizes(env, sizes)
        yaw_b = _yaw(box.data.root_quat_w.torch)
        ex = torch.stack([torch.cos(yaw_b), torch.sin(yaw_b), torch.zeros_like(yaw_b)], dim=1)
        ey = torch.stack([-torch.sin(yaw_b), torch.cos(yaw_b), torch.zeros_like(yaw_b)], dim=1)
        top = box.data.root_pos_w.torch.clone()
        top[:, 2] += 0.5 * size[:, 2]
        if offset is not None:
            top = top + offset[0].unsqueeze(1) * ex + offset[1].unsqueeze(1) * ey
        signs = torch.tensor([[1.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0]], device=env.device)
        corners = top.unsqueeze(1) + tag_half * (signs[None, :, :1] * ex.unsqueeze(1) + signs[None, :, 1:] * ey.unsqueeze(1))
        q = robot.data.root_quat_w.torch.unsqueeze(1).expand(n, 4, 4).reshape(-1, 4)
        p_b = math_utils.quat_apply_inverse(q, (corners - robot.data.root_pos_w.torch.unsqueeze(1)).reshape(-1, 3)).reshape(n, 4, 3)
        p_b = p_b - torch.tensor([cam_x, cam_y, cam_z], device=env.device)
        # body -> optical for a camera pitched down by tilt: R_bc = [[0, -s, c], [-1, 0, 0], [0, -c, -s]], p_c = R_bc^T p_b
        c, s_ = torch.cos(tilt).unsqueeze(1), torch.sin(tilt).unsqueeze(1)
        x_c = -p_b[..., 1]
        y_c = -s_ * p_b[..., 0] - c * p_b[..., 2]
        z_c = c * p_b[..., 0] - s_ * p_b[..., 2]
        u, v = x_c / z_c.clamp_min(1e-3), y_c / z_c.clamp_min(1e-3)
        in_img = (z_c > 0.05) & (u.abs() < tan_h) & (v.abs() < tan_v)
        under_head = (u > head_uv[0]) & (u < head_uv[1]) & (v > head_uv[2])
        cam_w = robot.data.root_pos_w.torch + math_utils.quat_apply(
            robot.data.root_quat_w.torch, torch.tensor([[cam_x, cam_y, cam_z]], device=env.device).expand(n, 3))
        faces = cam_w[:, 2] > top[:, 2] + 0.02
        near = (top - cam_w).norm(dim=1) < max_dist
        margin = torch.minimum(tan_h - u.abs(), tan_v - v.abs()).min(dim=1).values
        side = torch.stack([u, v], dim=-1).diff(dim=1, append=torch.stack([u, v], dim=-1)[:, :1]).norm(dim=-1).mean(dim=1)
        return (in_img & ~under_head).all(dim=1) & faces & near, margin, side


def box_camera_occluded(env: ManagerBasedEnv) -> torch.Tensor:
    """1 while a box covers the camera (set by :class:`perceived_box_pose` with blind contact)."""
    return env.box_camera_occluded.unsqueeze(1)


def goal_pose_in_robot_frame(env: ManagerBasedEnv, command_name: str = "box_goal") -> torch.Tensor:
    """Goal ``(x, y, cos dyaw, sin dyaw)`` in the robot yaw frame (from the map and odometry)."""
    pos, yaw_q = _robot_yaw_frame(env)
    term = env.command_manager.get_term(command_name)
    rel = math_utils.quat_apply_inverse(yaw_q, term.goal_w - pos)
    dyaw = wrap(term.goal_yaw - _yaw(yaw_q))
    return torch.stack([rel[:, 0], rel[:, 1], torch.cos(dyaw), torch.sin(dyaw)], dim=1)


class guessed_goal_pose(ManagerTermBase):
    """Goal as the real robot knows it: a guess until its floor sign (GOAL tag) is seen, then the true goal.

    On the robot the goal is first only where it was told to be, measured by eye, and the camera (up to ~1.7 m, and
    while pushing hardly past the box) reads the sign only near the end (deploy/run_push.py --goal_from_tag). In a
    fraction ``guess_frac`` of the episodes the observed goal is off by a uniform offset in a disk of radius
    ``guess_radius`` until the robot base comes within ``reveal_dist`` (per episode) of the true goal; from then on
    (latched) it is the true goal. Same output as :func:`goal_pose_in_robot_frame`; rewards and success use the true
    goal, so the policy must correct the push once the goal is revealed.
    """

    def __init__(self, cfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        n, dev = env.num_envs, env.device
        self.offset = torch.zeros(n, 2, device=dev)
        self.reveal_dist = torch.ones(n, device=dev)
        self.revealed = torch.ones(n, dtype=torch.bool, device=dev)

    def reset(self, env_ids=None):
        if env_ids is None or isinstance(env_ids, slice):
            ids = torch.arange(self.num_envs, device=self.device)[env_ids if isinstance(env_ids, slice) else slice(None)]
        else:
            ids = torch.as_tensor(env_ids, device=self.device)
        p = self.cfg.params
        k = len(ids)
        r = p.get("guess_radius", 0.4) * torch.sqrt(torch.rand(k, device=self.device))
        a = 2.0 * math.pi * torch.rand(k, device=self.device)
        guess = torch.rand(k, device=self.device) < p.get("guess_frac", 0.7)
        self.offset[ids] = torch.where(guess.unsqueeze(1), torch.stack([r * torch.cos(a), r * torch.sin(a)], 1), 0.0)
        lo, hi = p.get("reveal_dist_range", (0.6, 1.0))
        self.reveal_dist[ids] = lo + (hi - lo) * torch.rand(k, device=self.device)
        self.revealed[ids] = ~guess

    def __call__(self, env: ManagerBasedEnv, command_name: str = "box_goal", guess_frac: float = 0.7,
                 guess_radius: float = 0.4, reveal_dist_range: tuple[float, float] = (0.6, 1.0)) -> torch.Tensor:
        pos, yaw_q = _robot_yaw_frame(env)
        term = env.command_manager.get_term(command_name)
        near = torch.linalg.norm(term.goal_w[:, :2] - pos[:, :2], dim=1) < self.reveal_dist
        self.revealed |= near
        goal = term.goal_w.clone()
        goal[:, :2] += torch.where(self.revealed.unsqueeze(1), 0.0, self.offset)
        rel = math_utils.quat_apply_inverse(yaw_q, goal - pos)
        dyaw = wrap(term.goal_yaw - _yaw(yaw_q))
        return torch.stack([rel[:, 0], rel[:, 1], torch.cos(dyaw), torch.sin(dyaw)], dim=1)


# -- privileged (critic) ---------------------------------------------------------------------------


def box_state_privileged(env: ManagerBasedEnv, box_cfg=SceneEntityCfg("box")) -> torch.Tensor:
    """True box pose and velocity in the robot yaw frame, mass, and head contact force."""
    box = env.scene[box_cfg.name]
    pos, yaw_q = _robot_yaw_frame(env)
    rel = math_utils.quat_apply_inverse(yaw_q, box.data.root_pos_w.torch - pos)
    vel = math_utils.quat_apply_inverse(yaw_q, box.data.root_lin_vel_w.torch)
    dyaw = wrap(_yaw(box.data.root_quat_w.torch) - _yaw(yaw_q))
    mass = box.data.body_mass.torch.reshape(env.num_envs, -1)[:, :1]
    force = box_push_force(env).unsqueeze(1)
    up_z = math_utils.quat_apply(box.data.root_quat_w.torch, torch.tensor([[0.0, 0.0, 1.0]], device=env.device).expand(env.num_envs, 3))[:, 2:]
    return torch.cat(
        [rel, torch.cos(dyaw).unsqueeze(1), torch.sin(dyaw).unsqueeze(1), vel[:, :2], box.data.root_ang_vel_w.torch[:, 2:],
         mass, force / 50.0, up_z],
        dim=1,
    )


# -- rewards ---------------------------------------------------------------------------------------


class box_progress(ManagerTermBase):
    """Decrease of the box-goal distance per second [m/s] (positive when moving toward the goal)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.prev = box_goal_distance(env).clone()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.prev[ids] = box_goal_distance(self._env)[ids]

    def __call__(self, env, command_name: str = "box_goal", clip: float = 1.0):
        d = box_goal_distance(env, command_name)
        r = ((self.prev - d) / env.step_dt).clamp(-clip, clip)
        self.prev = d.clone()
        return r


class robot_box_approach(ManagerTermBase):
    """Decrease of the head-to-box distance per second, only while the box is not yet at the head."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.head_x = cfg.params["head_x"]
        self.prev = self._dist(env).clone()

    def _dist(self, env):
        pos, yaw_q = _robot_yaw_frame(env)
        fwd = math_utils.quat_apply(yaw_q, torch.tensor([[self.head_x, 0.0, 0.0]], device=env.device).expand(env.num_envs, 3))
        return (env.scene["box"].data.root_pos_w.torch[:, :2] - (pos + fwd)[:, :2]).norm(dim=1)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.prev[ids] = self._dist(self._env)[ids]

    def __call__(self, env, head_x: float, near: float = 0.35, clip: float = 1.0):
        d = self._dist(env)
        r = ((self.prev - d) / env.step_dt).clamp(-clip, clip) * (self.prev > near)
        self.prev = d.clone()
        return r


def box_centered_on_head(env, head_x: float, std: float = 0.08, box_cfg=SceneEntityCfg("box")):
    """While the box is at the head, reward a small lateral offset of its center."""
    box = env.scene[box_cfg.name]
    pos, yaw_q = _robot_yaw_frame(env)
    rel = math_utils.quat_apply_inverse(yaw_q, box.data.root_pos_w.torch - pos)
    sizes = env.command_manager.get_term("box_goal").box_size
    at_head = (rel[:, 0] > head_x) & (rel[:, 0] < head_x + 0.5 * sizes[:, :2].max(dim=1).values + 0.1)
    return torch.exp(-torch.square(rel[:, 1] / std)) * at_head


def success_bonus(env, time_bonus: float = 1.0) -> torch.Tensor:
    """Lump bonus on success (1 + time_bonus * remaining episode fraction), undoing the dt scaling."""
    succ = env.termination_manager.get_term("success").float()
    remaining = 1.0 - env.episode_length_buf.float() / env.max_episode_length
    return succ * (1.0 + time_bonus * remaining) / env.step_dt


def box_push_force(env) -> torch.Tensor:
    """Contact force [N] between the head (camera head + chin) and the box."""
    return env.scene["box_contact_head"].data.force_matrix_w.torch[:, 0].sum(dim=1).norm(dim=-1)


def box_body_contact(env) -> torch.Tensor:
    """Number of trunk and front-leg bodies touching the box (the box must be pushed with the head)."""
    f = env.scene["box_contact_body"].data.force_matrix_w.torch[:, 0].norm(dim=-1)
    return (f > 1.0).float().sum(dim=1)


# -- terminations ----------------------------------------------------------------------------------


def box_tipped(env, min_up_z: float = 0.7, box_cfg=SceneEntityCfg("box")) -> torch.Tensor:
    box = env.scene[box_cfg.name]
    up = math_utils.quat_apply(box.data.root_quat_w.torch, torch.tensor([[0.0, 0.0, 1.0]], device=env.device).expand(env.num_envs, 3))
    return up[:, 2].abs() < min_up_z


def box_at_goal(
    env, pos_threshold: float, yaw_threshold: float | None = None, seen_within: float | None = None, command_name: str = "box_goal"
):
    """Success: box within ``pos_threshold`` of the goal (and within ``yaw_threshold`` if given).

    ``seen_within`` [s] (stage 3l): the camera must also have read the box within that time, as the real robot can only
    declare success on a fresh reading of the lid tag (``env.box_time_since_seen``, set by :class:`perceived_box_pose`).
    """
    ok = box_goal_distance(env, command_name) < pos_threshold
    if yaw_threshold is not None:
        ok &= box_yaw_error(env, command_name).abs() < yaw_threshold
    if seen_within is not None and hasattr(env, "box_time_since_seen"):
        ok &= env.box_time_since_seen <= seen_within + 1e-6
    return ok


# -- curriculum ------------------------------------------------------------------------------------


def goal_distance_curriculum(
    env: ManagerBasedRLEnv,
    env_ids,
    event_name: str = "reset_box_and_goal",
    start_max: float = 1.2,
    end_max: float = 3.0,
    start_out_of_view: float = 0.0,
    end_out_of_view: float = 0.2,
    promote_at: float = 0.6,
    step: float = 0.1,
):
    """Grow the goal distance (and the out-of-view starts) when the recent success rate is high.

    The success rate is an exponential average over finished episodes. Returns the current level
    in [0, 1] for logging.
    """
    if not hasattr(env, "_goal_curriculum_level"):
        env._goal_curriculum_level = 0.0
        env._goal_curriculum_success = 0.0
    if env_ids is None or isinstance(env_ids, slice) or len(env_ids) == 0:
        return env._goal_curriculum_level
    succ = env.termination_manager.get_term("success")[env_ids].float().mean().item()
    env._goal_curriculum_success = 0.98 * env._goal_curriculum_success + 0.02 * succ
    if env._goal_curriculum_success > promote_at and env._goal_curriculum_level < 1.0:
        env._goal_curriculum_level = min(1.0, env._goal_curriculum_level + step)
        env._goal_curriculum_success = 0.5 * promote_at
    lvl = env._goal_curriculum_level
    params = env.event_manager.get_term_cfg(event_name).params
    params["goal_distance"] = (params["goal_distance"][0], start_max + lvl * (end_max - start_max))
    params["rel_out_of_view"] = start_out_of_view + lvl * (end_out_of_view - start_out_of_view)
    return lvl


# -- stage 3b: posture preference and goal orientation ---------------------------------------------


def low_posture_cost(env, h_ref: float = 0.22, action_name: str = "joint_pos") -> torch.Tensor:
    """Squared shortfall [m^2] of the commanded base height below ``h_ref``.

    Crouching lowers the head (needed for narrow boxes) but leaves little foot clearance and
    loads the knees; this soft cost makes the policy crouch only as much as the box requires.
    """
    h_cmd = env.action_manager.get_term(action_name).processed_actions[:, 3]
    return torch.square((h_ref - h_cmd).clamp(min=0.0))


def head_box_distance(env, head_x: float, command_name: str = "box_goal", robot_cfg=SceneEntityCfg("robot"), box_cfg=SceneEntityCfg("box")) -> torch.Tensor:
    """Horizontal distance [m] from the front of the head to the box footprint (zero when over or touching it)."""
    robot, box = env.scene[robot_cfg.name], env.scene[box_cfg.name]
    yaw_r, yaw_b = _yaw(robot.data.root_quat_w.torch), _yaw(box.data.root_quat_w.torch)
    head = robot.data.root_pos_w.torch[:, :2] + head_x * torch.stack((torch.cos(yaw_r), torch.sin(yaw_r)), dim=1)
    rel = head - box.data.root_pos_w.torch[:, :2]
    c, s = torch.cos(yaw_b), torch.sin(yaw_b)
    local = torch.stack((c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]), dim=1)
    half = 0.5 * env.command_manager.get_term(command_name).box_size[:, :2]
    return torch.linalg.norm((local.abs() - half).clamp_min(0.0), dim=1)


def posture_for_box(
    env,
    head_x: float,
    near: float = 0.20,
    far: float = 0.40,
    h_normal: float = 0.27,
    contact_ratio: float = 0.45,
    z_min: float = 0.09,
    z_max: float = 0.24,
    head_dz: float = -0.03,
    action_name: str = "joint_pos",
    command_name: str = "box_goal",
) -> torch.Tensor:
    """Squared posture error [m^2]: walk at the normal height, crouch only by the box, to a height that depends on it.

    Far from the box the commanded height and nose-down pitch should be the normal ones. Close to it, the centre of
    the head should be a little below the centre of the box (``contact_ratio`` of its height), within what the head
    can reach. In between, the two blend linearly.
    """
    cmd = env.action_manager.get_term(action_name).processed_actions
    h, pitch = cmd[:, 3], cmd[:, 4]
    lever = head_x * torch.sin(pitch)
    z_head = h + head_dz - lever
    z_goal = (contact_ratio * env.command_manager.get_term(command_name).box_size[:, 2]).clamp(z_min, z_max)
    away = ((head_box_distance(env, head_x, command_name) - near) / (far - near)).clamp(0.0, 1.0)
    return away * (torch.square(h - h_normal) + torch.square(lever)) + (1.0 - away) * torch.square(z_head - z_goal)


def backward_speed(env, free: float = 0.05, robot_cfg=SceneEntityCfg("robot")) -> torch.Tensor:
    """Backward speed of the base beyond ``free`` [m/s] (stage 3n: the policy backed off 10-30 times per push to look at a
    box it had lost under the head). Use with a negative weight."""
    vx = env.scene[robot_cfg.name].data.root_lin_vel_b.torch[:, 0]
    return (-vx - free).clamp_min(0.0)


def command_sign_flip(env, axes: tuple[int, ...] = (0, 1, 2)) -> torch.Tensor:
    """Sign flips of the push commands (vx, vy, wz raw actions): sum of ``max(0, -a_t * a_t-1)``.

    Stage 3q: on the real robot 3n switched vx between +0.6 and -0.3 m/s, vy between +-0.3 m/s and wz between +-1 rad/s
    every 0.1-0.3 s; in the failed pushes the body then turned at 2-7 rad/s with 20-27 deg of roll or pitch (stumbles)
    and tipped the low box. Use with a negative weight.
    """
    a, prev = env.action_manager.action[:, list(axes)], env.action_manager.prev_action[:, list(axes)]
    return (-a * prev).clamp_min(0.0).sum(dim=1)


def box_tilt_cost(env, free_deg: float = 5.0, box_cfg=SceneEntityCfg("box")) -> torch.Tensor:
    """Squared box tilt [rad^2] beyond ``free_deg``: warns before the box tips over."""
    box = env.scene[box_cfg.name]
    up = math_utils.quat_apply(box.data.root_quat_w.torch, torch.tensor([[0.0, 0.0, 1.0]], device=env.device).expand(env.num_envs, 3))
    tilt = torch.acos(up[:, 2].clamp(-1.0, 1.0))
    return torch.square((tilt - math.radians(free_deg)).clamp(min=0.0))


def box_tilt_cost_blind(env, free_deg: float = 5.0, box_cfg=SceneEntityCfg("box")) -> torch.Tensor:
    """:func:`box_tilt_cost` only while the box covers the camera (pushing blind)."""
    return box_tilt_cost(env, free_deg, box_cfg) * env.box_camera_occluded


def box_yaw_near_goal(env, near: float = 0.2, std: float = 0.15, command_name: str = "box_goal") -> torch.Tensor:
    """Dense yaw alignment reward once the box is within ``near`` [m] of the goal (fine adjustment)."""
    close = box_goal_distance(env, command_name) < near
    return torch.exp(-box_yaw_error(env, command_name).abs() / std) * close


class box_yaw_progress(ManagerTermBase):
    """Decrease of the box-goal yaw error per second [rad/s] (with the box symmetry)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.prev = box_yaw_error(env).abs().clone()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.prev[ids] = box_yaw_error(self._env).abs()[ids]

    def __call__(self, env, clip: float = 2.0):
        e = box_yaw_error(env).abs()
        r = ((self.prev - e) / env.step_dt).clamp(-clip, clip)
        self.prev = e.clone()
        return r


class box_yaw_regress(ManagerTermBase):
    """Increase of the box-goal yaw error per second [rad/s] (with the box symmetry), zero when it decreases.

    Stage 3j: up to 3i the policy turned every box by about half a turn in the same direction, also a box that
    started aligned; the yaw progress term alone pays the way back. Use with a negative weight.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.prev = box_yaw_error(env).abs().clone()

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.prev[ids] = box_yaw_error(self._env).abs()[ids]

    def __call__(self, env, clip: float = 2.0):
        e = box_yaw_error(env).abs()
        r = ((e - self.prev) / env.step_dt).clamp(0.0, clip)
        self.prev = e.clone()
        return r


def goal_yaw_curriculum(
    env: ManagerBasedRLEnv,
    env_ids,
    event_name: str = "reset_box_and_goal",
    start_tol_deg: float = 45.0,
    end_tol_deg: float = 15.0,
    start_offset_deg: float = 20.0,
    end_offset_deg: float = 180.0,
    promote_at: float = 0.6,
    step: float = 0.1,
    start_pos_tol: float | None = None,
    end_pos_tol: float | None = None,
):
    """Tighten the yaw tolerance and widen the goal yaw offset when the recent success rate is high.

    With ``start_pos_tol``/``end_pos_tol`` [m] it also tightens the position tolerance.
    """
    tols = (start_tol_deg, end_tol_deg, start_offset_deg, end_offset_deg, start_pos_tol, end_pos_tol)
    if not hasattr(env, "_yaw_curriculum_level"):
        env._yaw_curriculum_level = 0.0
        env._yaw_curriculum_success = 0.0
        _apply_yaw_level(env, 0.0, event_name, *tols)
    if env_ids is None or isinstance(env_ids, slice) or len(env_ids) == 0:
        return env._yaw_curriculum_level
    succ = env.termination_manager.get_term("success")[env_ids].float().mean().item()
    # slow average: the success signal arrives at every reset, the policy adapts over iterations
    env._yaw_curriculum_success = 0.998 * env._yaw_curriculum_success + 0.002 * succ
    if env._yaw_curriculum_success > promote_at and env._yaw_curriculum_level < 1.0:
        env._yaw_curriculum_level = min(1.0, env._yaw_curriculum_level + step)
        env._yaw_curriculum_success = 0.5 * promote_at
        _apply_yaw_level(env, env._yaw_curriculum_level, event_name, *tols)
    return env._yaw_curriculum_level


def _apply_yaw_level(env, lvl, event_name, start_tol, end_tol, start_off, end_off, start_pos=None, end_pos=None):
    tol = math.radians(start_tol + lvl * (end_tol - start_tol))
    off = math.radians(start_off + lvl * (end_off - start_off))
    env.termination_manager.get_term_cfg("success").params["yaw_threshold"] = tol
    if start_pos is not None:
        env.termination_manager.get_term_cfg("success").params["pos_threshold"] = start_pos + lvl * (end_pos - start_pos)
    env.event_manager.get_term_cfg(event_name).params["goal_yaw_offset"] = (-off, off)
