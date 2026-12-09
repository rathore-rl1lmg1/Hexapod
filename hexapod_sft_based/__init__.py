# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""AX-12A hexapod: robot config, scenes, spawn script and flat/rough HIMLoco velocity tasks. See README.md.

The tasks use HIMLoco's env class and runner: train them with himloco_lab/scripts/himloco_rsl_rl/train.py.
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="Isaac-Velocity-Flat-Hexapod-v0",
    entry_point="himloco_lab.envs:HimlocoManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:HexapodFlatEnvCfg",
        "himloco_rsl_rl_cfg": f"{agents.__name__}.himloco_rsl_rl_cfg:HexapodFlatHIMRunnerCfg",
        "hexapod_ppo_cfg": f"{agents.__name__}.hexapod_ppo_cfg:HexapodFlatPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Flat-Hexapod-Play-v0",
    entry_point="himloco_lab.envs:HimlocoManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.flat_env_cfg:HexapodFlatEnvCfg_PLAY",
        "himloco_rsl_rl_cfg": f"{agents.__name__}.himloco_rsl_rl_cfg:HexapodFlatHIMRunnerCfg",
        "hexapod_ppo_cfg": f"{agents.__name__}.hexapod_ppo_cfg:HexapodFlatPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-Hexapod-v0",
    entry_point="himloco_lab.envs:HimlocoManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:HexapodRoughEnvCfg",
        "himloco_rsl_rl_cfg": f"{agents.__name__}.himloco_rsl_rl_cfg:HexapodRoughHIMRunnerCfg",
        "hexapod_ppo_cfg": f"{agents.__name__}.hexapod_ppo_cfg:HexapodRoughPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-Velocity-Rough-Hexapod-Play-v0",
    entry_point="himloco_lab.envs:HimlocoManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough_env_cfg:HexapodRoughEnvCfg_PLAY",
        "himloco_rsl_rl_cfg": f"{agents.__name__}.himloco_rsl_rl_cfg:HexapodRoughHIMRunnerCfg",
        "hexapod_ppo_cfg": f"{agents.__name__}.hexapod_ppo_cfg:HexapodRoughPPORunnerCfg",
    },
)
