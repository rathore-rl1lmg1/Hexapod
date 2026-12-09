# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""HIMLoco velocity task for the AX-12A hexapod on HIMLoco's terrain scaled to the hexapod.

Subclasses HIMLoco's Go2 ``RobotEnvCfg`` (himloco_lab, ``tasks/locomotion/robots/go2/velocity_env_cfg.py``),
so it has the same MDP:

* actor ("policy" group): proprioception only - command, base angular velocity, projected gravity, leg
  joint positions and velocities, last action. The HIMLoco runner stacks the last 6 steps of it
  (``history_length=5``) for the estimator, which predicts base linear velocity and a 16-d latent.
* critic ("critic" group): the policy terms in the same order, then true base linear velocity, the external
  force on the base and a height scan. HIMLoco's estimator reads the linear velocity at that position, so
  keep the order.
* HIMLoco rewards (``rewards_cfg.HexapodRewardsCfg``), periodic external forces,
  terrain and command-speed curricula.

Train with HIMLoco's scripts (``himloco_lab/scripts/himloco_rsl_rl/train.py``), see README.md.
"""

from himloco_lab.tasks.locomotion import mdp
from himloco_lab.tasks.locomotion.robots.go2.velocity_env_cfg import RobotEnvCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass

from .hexapod_cfg import (
    BASE_BODY_NAME,
    HEXAPOD_CFG,
    LEG_JOINT_NAMES,
    NOMINAL_BASE_HEIGHT,
)
from .hexapod_scene_cfg import HexapodRoughSceneCfg
from .rewards_cfg import HexapodRewardsCfg

# Bodies whose contact with the ground ends the episode (the body and the camera on top of it).
ILLEGAL_CONTACT_BODIES = [BASE_BODY_NAME, "camera_mount"]

# Commands: the hexapod is ~1/3 the Go2's height, and AX-12A legs are slow.
LIN_VEL_X_START = (-0.2, 0.2)
LIN_VEL_X_LIMIT = (-0.3, 0.3)  # the speed curriculum widens lin_vel_x up to this
LIN_VEL_Y = (-0.15, 0.15)
ANG_VEL_Z = (-1.0, 1.0)


def _hexapod_height_scanner(size: tuple[float, float]) -> RayCasterCfg:
    return RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + BASE_BODY_NAME,
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.05, size=list(size)),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class HexapodRoughEnvCfg(RobotEnvCfg):
    """HIMLoco velocity tracking for the hexapod on the scaled HIMLoco terrain."""

    # All reward terms and weights live in rewards_cfg.py.
    rewards: HexapodRewardsCfg = HexapodRewardsCfg()

    def __post_init__(self):
        # Scene changes go before the parent's __post_init__, which then sets the sensor update periods,
        # the terrain curriculum flag and the physics material from them.

        # ---- scene ----
        self.scene.num_envs = 4096
        self.scene.env_spacing = 1.0
        self.scene.robot = HEXAPOD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.terrain = HexapodRoughSceneCfg().terrain
        self.scene.terrain.terrain_generator = self.scene.terrain.terrain_generator.copy()
        self.scene.terrain.max_init_terrain_level = 5
        # Height scans scaled from the Go2's (1.6 x 1.0 m and 0.3 x 0.4 m at 0.1/0.05 m) to the hexapod's
        # ~0.6 x 0.55 m footprint.
        self.scene.height_scanner = _hexapod_height_scanner((0.8, 0.6))
        self.scene.base_height_scanner = _hexapod_height_scanner((0.2, 0.2))
        # Plain dome light (the Go2 scene's HDR sky is downloaded from Nucleus).
        self.scene.sky_light = AssetBaseCfg(
            prim_path="/World/skyLight",
            spawn=sim_utils.DomeLightCfg(intensity=750.0, color=(0.9, 0.9, 0.9)),
        )

        super().__post_init__()

        # ---- commands ----
        cmd = self.commands.base_velocity
        cmd.ranges.lin_vel_x = LIN_VEL_X_START
        cmd.ranges.lin_vel_y = LIN_VEL_Y
        cmd.ranges.ang_vel_z = ANG_VEL_Z
        cmd.curriculums_limit_ranges = LIN_VEL_X_LIMIT
        cmd.low_vel_env_lin_x_ranges = LIN_VEL_X_START
        cmd.min_command_norm = 0.05

        # ---- actions: the 18 leg joints; the camera tilt holds its default ----
        self.actions.JointPositionAction.joint_names = list(LEG_JOINT_NAMES)
        self.actions.JointPositionAction.preserve_order = True

        # ---- observations: leg joints only (same order as the actions), in both groups ----
        leg_joints = SceneEntityCfg("robot", joint_names=list(LEG_JOINT_NAMES), preserve_order=True)
        for group in (self.observations.policy, self.observations.critic):
            group.joint_pos_rel.params = {"asset_cfg": leg_joints}
            group.joint_vel_rel.params = {"asset_cfg": leg_joints}
        self.observations.critic.base_external_force.params = {
            "asset_cfg": SceneEntityCfg("robot", body_names=BASE_BODY_NAME)
        }
        # Subtract the nominal base height so flat ground reads ~0.
        self.observations.critic.height_scanner.params = {
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            "offset": NOMINAL_BASE_HEIGHT,
        }

        # ---- events: forces and masses scaled from the 15 kg Go2 to the 2.8 kg hexapod ----
        self.events.add_base_mass.params["asset_cfg"] = SceneEntityCfg("robot", body_names=BASE_BODY_NAME)
        self.events.add_base_mass.params["mass_distribution_params"] = (-0.2, 0.4)
        self.events.randomize_rigid_body_com.params["asset_cfg"] = SceneEntityCfg("robot", body_names=BASE_BODY_NAME)
        self.events.randomize_rigid_body_com.params["com_range"] = {
            "x": (-0.01, 0.01),
            "y": (-0.01, 0.01),
            "z": (-0.01, 0.01),
        }
        self.events.external_force.params["asset_cfg"] = SceneEntityCfg("robot", body_names=BASE_BODY_NAME)
        self.events.external_force.params["force_range"] = (-5.0, 5.0)
        self.events.push_robot.params["asset_cfg"] = SceneEntityCfg("robot", body_names=BASE_BODY_NAME)
        self.events.push_robot.params["velocity_range"] = {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}
        self.events.reset_base.params["pose_range"] = {"x": (-0.2, 0.2), "y": (-0.2, 0.2), "yaw": (0.0, 0.0)}
        # The default pose is all zeros, so the Go2's scale-based joint reset would do nothing.
        self.events.reset_robot_joints = EventTerm(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=list(LEG_JOINT_NAMES)),
                "position_range": (-0.1, 0.1),
                "velocity_range": (0.0, 0.0),
            },
        )

        # ---- terminations ----
        self.terminations.base_contact.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names=ILLEGAL_CONTACT_BODIES
        )
        # 4 m tiles (the Go2 terrain's are 8 m).
        self.terminations.terrain_out_of_bounds.params["distance_buffer"] = 1.0


@configclass
class HexapodRoughEnvCfg_PLAY(HexapodRoughEnvCfg):
    """Like HIMLoco's ``RobotPlayEnvCfg``: 64 robots walking straight ahead across every difficulty level."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 64
        self.scene.terrain.terrain_generator.num_cols = 10
        self.scene.terrain.max_init_terrain_level = 10
        self.scene.terrain.terrain_generator.curriculum = True
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.ranges = mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(0.2, 0.2), lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0)
        )
        self.commands.base_velocity.low_vel_env_lin_x_ranges = (0.2, 0.2)
        self.events.add_base_mass = None
        self.events.randomize_rigid_body_com = None
        self.events.push_robot = None
