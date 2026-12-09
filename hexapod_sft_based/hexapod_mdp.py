# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Hexapod-specific MDP terms.

The hexapod's foot links are merged into the tibias on import, and a tibia's origin is its knee joint.
HIMLoco's ``feet_height_body`` uses body origins as foot positions, so here the foot contact point is the
tibia pose plus the URDF foot offset (``hexapod_cfg.FOOT_OFFSETS``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def foot_positions_w(asset: Articulation, body_ids, foot_offsets: torch.Tensor) -> torch.Tensor:
    """World positions of the foot contact points, shape (num_envs, num_feet, 3).

    ``foot_offsets`` is (num_feet, 3): each foot's position in its tibia's frame, in ``body_ids`` order.
    """
    tibia_pos = asset.data.body_pos_w[:, body_ids, :]
    tibia_quat = asset.data.body_quat_w[:, body_ids, :]
    offsets = foot_offsets.to(tibia_pos.device).unsqueeze(0).expand(tibia_pos.shape[0], -1, -1)
    return tibia_pos + math_utils.quat_apply(tibia_quat.reshape(-1, 4), offsets.reshape(-1, 3)).view_as(tibia_pos)


def feet_height_body(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    foot_offsets: list[list[float]],
    target_height: float,
    command_name: str | None = None,
) -> torch.Tensor:
    """HIMLoco's ``feet_height_body`` with foot points offset from the tibia frames.

    Penalizes (foot height in the body frame - target)^2, weighted by each foot's horizontal speed
    relative to the body, so only swinging feet are pushed toward the target height.
    ``asset_cfg.body_names`` must list the tibias in the same order as ``foot_offsets``
    (use ``preserve_order=True``).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    offsets = torch.tensor(foot_offsets, dtype=torch.float32, device=env.device)
    feet_w = foot_positions_w(asset, asset_cfg.body_ids, offsets)
    num_feet = feet_w.shape[1]

    root_quat = asset.data.root_quat_w.unsqueeze(1).expand(-1, num_feet, -1).reshape(-1, 4)
    rel_pos = (feet_w - asset.data.root_pos_w.unsqueeze(1)).reshape(-1, 3)
    feet_b = math_utils.quat_apply_inverse(root_quat, rel_pos).view(env.num_envs, num_feet, 3)

    # Foot velocity: tibia linear velocity + angular velocity x offset (rigid point on the tibia).
    tibia_lin_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :]
    tibia_ang_vel = asset.data.body_ang_vel_w[:, asset_cfg.body_ids, :]
    r = feet_w - asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    feet_vel_w = tibia_lin_vel + torch.cross(tibia_ang_vel, r, dim=-1)
    rel_vel = (feet_vel_w - asset.data.root_lin_vel_w.unsqueeze(1)).reshape(-1, 3)
    feet_vel_b = math_utils.quat_apply_inverse(root_quat, rel_vel).view(env.num_envs, num_feet, 3)

    height_error = torch.square(feet_b[:, :, 2] - target_height)
    lateral_speed = torch.linalg.norm(feet_vel_b[:, :, :2], dim=2)
    reward = torch.sum(height_error * lateral_speed, dim=1)
    if command_name is not None:
        reward *= torch.linalg.norm(env.command_manager.get_command(command_name), dim=1) > 0.1
    return reward


def feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    foot_offsets: list[list[float]],
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    """Penalizes the horizontal speed of feet that touch the ground, measured at the foot contact point.

    Isaac Lab's ``feet_slide`` uses the body origin, here the knee, which moves even when the foot is planted
    and the tibia rotates about it. ``sensor_cfg`` and ``asset_cfg`` must list the tibias in the same order as
    ``foot_offsets`` (use ``preserve_order=True``).
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    in_contact = forces.norm(dim=-1).max(dim=1)[0] > contact_threshold

    asset: Articulation = env.scene[asset_cfg.name]
    offsets = torch.tensor(foot_offsets, dtype=torch.float32, device=env.device)
    feet_w = foot_positions_w(asset, asset_cfg.body_ids, offsets)
    r = feet_w - asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    feet_vel_w = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :] + torch.cross(
        asset.data.body_ang_vel_w[:, asset_cfg.body_ids, :], r, dim=-1
    )
    return torch.sum(feet_vel_w[:, :, :2].norm(dim=-1) * in_contact, dim=1)


def feet_stuck(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_name: str,
    max_time: float = 0.5,
    command_threshold: float = 0.1,
) -> torch.Tensor:
    """Penalize feet that stay planted or stay in the air longer than ``max_time`` while walking.

    Catches the "3 legs always down, 3 legs always up" shuffle: every foot has to keep alternating.
    Returns the sum over feet of the seconds past ``max_time`` (0 for a foot stepping normally).
    """
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    air = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    over = torch.clamp(air - max_time, min=0.0) + torch.clamp(contact - max_time, min=0.0)
    moving = torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > command_threshold
    return torch.sum(over, dim=1) * moving
