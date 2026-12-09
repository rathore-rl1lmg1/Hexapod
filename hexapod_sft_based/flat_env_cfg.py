# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""HIMLoco velocity task for the AX-12A hexapod on flat ground.

Same MDP as ``HexapodRoughEnvCfg`` (HIMLoco actor/critic observations, rewards and events). The ground is a
generated flat mesh rather than an infinite plane: the height scanners ray-cast against meshes, and keeping
them gives the actor and critic the same observation sizes as the rough task, so a flat policy can be
fine-tuned on rough terrain.
"""

import isaaclab.terrains as terrain_gen
from isaaclab.utils import configclass

from .rough_env_cfg import HexapodRoughEnvCfg, HexapodRoughEnvCfg_PLAY

FLAT_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=10.0,
    num_rows=5,
    num_cols=5,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    curriculum=False,
    sub_terrains={"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.0)},
)


def _make_flat(cfg: HexapodRoughEnvCfg) -> None:
    cfg.scene.terrain.terrain_generator = FLAT_TERRAIN_CFG.copy()
    cfg.scene.terrain.max_init_terrain_level = None  # spread robots over the whole grid
    cfg.curriculum.terrain_levels = None


@configclass
class HexapodFlatEnvCfg(HexapodRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _make_flat(self)


@configclass
class HexapodFlatEnvCfg_PLAY(HexapodRoughEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _make_flat(self)
        self.scene.terrain.terrain_generator.num_cols = 5
