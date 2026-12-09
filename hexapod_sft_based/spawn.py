# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Spawn the AX-12A hexapod on flat ground or rough terrain and hold its standing pose.

Run from the IsaacLab root:

    ./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/hexapod_sft_based/spawn.py --terrain flat
    ./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/hexapod_sft_based/spawn.py --terrain rough --num_envs 16
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Spawn the AX-12A hexapod in Isaac Sim.")
parser.add_argument(
    "--terrain",
    choices=("flat", "rough", "rough_go2"),
    default="flat",
    help="flat plane, rough = HIMLoco terrain scaled to the hexapod, rough_go2 = original Go2-sized HIMLoco terrain.",
)
parser.add_argument("--num_envs", type=int, default=1, help="Number of hexapods.")
parser.add_argument("--env_spacing", type=float, default=0.6, help="Spacing between hexapods on flat ground [m].")
parser.add_argument(
    "--reset_interval", type=float, default=10.0, help="Respawn every N seconds of sim time (0 = never)."
)
parser.add_argument(
    "--max_steps", type=int, default=0, help="Stop after this many physics steps (0 = run until the window closes)."
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below needs the simulator running."""

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveScene

from isaaclab_tasks.manager_based.locomotion.hexapod_sft_based.hexapod_scene_cfg import (
    HexapodFlatSceneCfg,
    HexapodRoughGo2SceneCfg,
    HexapodRoughSceneCfg,
)

SCENES = {"flat": HexapodFlatSceneCfg, "rough": HexapodRoughSceneCfg, "rough_go2": HexapodRoughGo2SceneCfg}

PHYSICS_DT = 0.005  # 200 Hz


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=PHYSICS_DT, device=args_cli.device))

    scene_cls = SCENES[args_cli.terrain]
    scene = InteractiveScene(scene_cls(num_envs=args_cli.num_envs, env_spacing=args_cli.env_spacing))
    robot = scene["robot"]

    sim.reset()

    # Look at the first hexapod from the front-left.
    origin = scene.env_origins[0].tolist()
    sim.set_camera_view(
        eye=[origin[0] + 0.6, origin[1] + 0.6, origin[2] + 0.4], target=[origin[0], origin[1], origin[2] + 0.05]
    )

    print(f"[hexapod] terrain={args_cli.terrain} num_envs={args_cli.num_envs}")
    print(f"[hexapod] joints ({robot.num_joints}): {robot.joint_names}")
    print(f"[hexapod] bodies ({robot.num_bodies}): {robot.body_names}")
    print(f"[hexapod] total mass: {robot.data.default_mass[0].sum().item():.3f} kg")

    reset_steps = int(args_cli.reset_interval / PHYSICS_DT) if args_cli.reset_interval > 0 else 0
    step = 0
    while simulation_app.is_running():
        if reset_steps and step % reset_steps == 0:
            # Respawn at the default pose above each env origin.
            root_state = robot.data.default_root_state.clone()
            root_state[:, :3] += scene.env_origins
            robot.write_root_pose_to_sim(root_state[:, :7])
            robot.write_root_velocity_to_sim(root_state[:, 7:])
            robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
            scene.reset()
            if step > 0:
                print(f"[hexapod] base height above env origin: {robot.data.root_pos_w[:, 2] - scene.env_origins[:, 2]}")

        # Hold the standing pose.
        robot.set_joint_position_target(robot.data.default_joint_pos)
        scene.write_data_to_sim()
        sim.step()
        scene.update(PHYSICS_DT)
        step += 1

        if args_cli.max_steps and step >= args_cli.max_steps:
            break

    print(f"[hexapod] final base height above env origin: {robot.data.root_pos_w[:, 2] - scene.env_origins[:, 2]}")


if __name__ == "__main__":
    main()
    simulation_app.close()
