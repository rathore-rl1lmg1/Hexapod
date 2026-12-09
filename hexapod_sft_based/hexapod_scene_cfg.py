

"""Flat-ground and rough-terrain scenes for the AX-12A hexapod.

``HexapodFlatSceneCfg``  - infinite flat plane.
``HexapodRoughSceneCfg``    - HIMLoco's rough terrain scaled down to the hexapod (``HEXAPOD_HIMLOCO_TERRAINS_CFG``).
``HexapodRoughGo2SceneCfg`` - HIMLoco's original Go2 terrain (``COBBLESTONE_ROAD_CFG``), unscaled.

Neither scene uses Nucleus textures, so they also work offline (HIMLoco's terrain is generated locally).
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

# Requires himloco_lab installed in the same Python env (`pip install -e himloco_lab/source/himloco_lab`).
import himloco_lab.terrains as him_terrains
import isaaclab.terrains as terrain_gen
from himloco_lab.tasks.locomotion.robots.go2.velocity_env_cfg import COBBLESTONE_ROAD_CFG

from .hexapod_cfg import HEXAPOD_CFG

##
# Terrain
##

_GROUND_MATERIAL = sim_utils.RigidBodyMaterialCfg(
    friction_combine_mode="multiply",
    restitution_combine_mode="multiply",
    static_friction=1.0,
    dynamic_friction=1.0,
)

# HIMLoco's COBBLESTONE_ROAD_CFG (himloco_lab, go2 velocity task) with the same sub-terrains and
# proportions, scaled to the hexapod. The Go2 stands ~0.30 m tall, the hexapod ~0.09 m, so heights are
# cut to roughly 1/3 (stairs to what the leg geometry can climb, see README "Stairs"). Slope ranges are
# gradients and stay the same. Tiles and platforms are halved; stair treads stay at a real-stair 0.25 m.
#
#                         Go2 (original)          hexapod (this config)
#   tile / border         8 m / 25 m              4 m / 10 m
#   platform              3.0 m                   1.5 m
#   slopes                0 - 0.4 grad            0 - 0.4 grad
#   slope noise           1 - 8 cm                0.5 - 3 cm
#   stairs riser / tread  5 - 23 cm / 0.30 m      2 - 13 cm / 0.25 m
#   obstacles h / size    5 - 15 cm / 1 - 2 m     2 - 6 cm / 0.25 - 0.6 m
# Tallest riser the hexapod's design can climb on 0.25 m treads (URDF kinematics + static torque check,
# see README "Stairs"): 13 cm passes, 14 cm does not.
HEXAPOD_MAX_STAIR_HEIGHT = 0.13

HEXAPOD_HIMLOCO_TERRAINS_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(4.0, 4.0),
    border_width=10.0,
    num_rows=10,  # difficulty levels (row 0 = easiest)
    num_cols=20,  # terrain types, by the proportions below
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.05, slope_range=(0.0, 0.4), platform_width=1.5, border_width=0.0
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.05, slope_range=(0.0, 0.4), platform_width=1.5, border_width=0.0
        ),
        "hf_slope_with_noise": him_terrains.HfPyramidSlopeWithNoiseCfg(
            proportion=0.2,
            slope_range=(0.0, 0.4),
            platform_width=1.5,
            border_width=0.0,
            noise_amplitude_range=(0.005, 0.03),
            noise_step=0.005,
            downsampled_scale=0.1,
        ),
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.3, step_height_range=(0.02, HEXAPOD_MAX_STAIR_HEIGHT), step_width=0.25, platform_width=1.5, border_width=0.0
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.3, step_height_range=(0.02, HEXAPOD_MAX_STAIR_HEIGHT), step_width=0.25, platform_width=1.5, border_width=0.0
        ),
        "discrete_obstacles": him_terrains.HfDiscreteObstaclesTerrainCfg(
            proportion=0.1,
            max_height_range=(0.02, 0.06),
            obstacle_size_range=(0.25, 0.6),
            num_obstacles=20,
            platform_width=1.5,
        ),
    },
)
"""HIMLoco terrain scaled to the hexapod (stairs 2-13 cm, noise 0.5-3 cm, obstacles 2-6 cm)."""


##
# Scenes
##


@configclass
class HexapodFlatSceneCfg(InteractiveSceneCfg):
    """Hexapod(s) on an infinite flat plane."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=_GROUND_MATERIAL,
        debug_vis=False,
    )

    robot: ArticulationCfg = HEXAPOD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # Contact forces on every body; foot contacts are on the ``.*_tibia`` bodies (feet are merged into them).
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=750.0, color=(0.9, 0.9, 0.9)),
    )


@configclass
class HexapodRoughSceneCfg(HexapodFlatSceneCfg):
    """Hexapod(s) on HIMLoco's terrain scaled to the hexapod (robots are placed at sub-terrain origins)."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=HEXAPOD_HIMLOCO_TERRAINS_CFG,
        # Spread robots over every difficulty row; set 0 to spawn them all on the easiest row.
        max_init_terrain_level=HEXAPOD_HIMLOCO_TERRAINS_CFG.num_rows - 1,
        collision_group=-1,
        physics_material=_GROUND_MATERIAL,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.45, 0.45, 0.5)),
        debug_vis=False,
    )


@configclass
class HexapodRoughGo2SceneCfg(HexapodFlatSceneCfg):
    """Hexapod(s) on HIMLoco's original, Go2-sized terrain (stairs 5-23 cm, obstacles 5-15 cm)."""

    terrain = HexapodRoughSceneCfg().terrain.replace(
        terrain_generator=COBBLESTONE_ROAD_CFG,
        # Row 0 is the easiest (5 cm stairs/obstacles); rows above ~4 have steps over the 13 cm the hexapod can climb.
        max_init_terrain_level=0,
    )
