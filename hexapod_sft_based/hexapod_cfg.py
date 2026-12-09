"""Articulation configuration for the AX-12A hexapod (18 leg joints + 1 camera tilt joint).
Legs are named ``{l,r}{f,m,r}`` (left/right, front/middle/rear) and every leg has a
``*_coxa_joint`` (yaw, about +z), ``*_femur_joint`` and ``*_tibia_joint``.
"""

import os
import xml.etree.ElementTree as ET

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass


LEG_NAMES = ("lf", "lm", "lr", "rf", "rm", "rr")
"""Legs: left/right x front/middle/rear."""

COXA_JOINT_NAMES = tuple(f"{leg}_coxa_joint" for leg in LEG_NAMES)
FEMUR_JOINT_NAMES = tuple(f"{leg}_femur_joint" for leg in LEG_NAMES)
TIBIA_JOINT_NAMES = tuple(f"{leg}_tibia_joint" for leg in LEG_NAMES)
LEG_JOINT_NAMES = COXA_JOINT_NAMES + FEMUR_JOINT_NAMES + TIBIA_JOINT_NAMES
CAMERA_TILT_JOINT_NAME = "camera_tilt_joint"

BASE_BODY_NAME = "base_link"

FOOT_BODY_NAMES = tuple(f"{leg}_tibia" for leg in LEG_NAMES)
FOOT_BODY_REGEX = ".*_tibia"

# Joint order on the real robot (servo bus order), used by HIMLoco's deploy-config export to map sim joint
# indices to hardware ones. Assumed leg by leg, coxa -> femur -> tibia, then the camera tilt: change it to
# match your servo IDs.
JOINT_SDK_NAMES = [f"{leg}_{part}_joint" for leg in LEG_NAMES for part in ("coxa", "femur", "tibia")] + [
    CAMERA_TILT_JOINT_NAME
]


DEFAULT_URDF_PATH = os.environ.get(
    "HEXAPOD_URDF_PATH",
    os.path.expanduser("~/Documents/urdf/hexapod_urdf_package/hexapod.urdf"),
)


def _read_foot_offsets(urdf_path: str) -> dict[str, tuple[float, float, float]]:
    """Foot contact point in each tibia's frame, from the URDF's fixed ``<leg>_foot_joint`` origins.

    The foot links are merged into the tibias on import, so rewards that need foot positions add these
    offsets to the tibia pose.
    """
    root = ET.parse(urdf_path).getroot()
    offsets = {}
    for leg in LEG_NAMES:
        joint = root.find(f"joint[@name='{leg}_foot_joint']")
        offsets[leg] = tuple(float(v) for v in joint.find("origin").get("xyz").split())
    return offsets


FOOT_OFFSETS = _read_foot_offsets(DEFAULT_URDF_PATH)
"""Foot contact point in the tibia frame for each leg, in ``LEG_NAMES`` order (about 10 cm below the knee)."""

NOMINAL_BASE_HEIGHT = 0.0901
# Spawn 2 cm above the nominal height so the feet settle onto the ground instead of starting in it.
_SPAWN_HEIGHT = NOMINAL_BASE_HEIGHT + 0.02

# AX-12A at 12 V: 1.5 N*m stall torque, 59 rpm no-load speed
AX12A_EFFORT_LIMIT = 1.5
AX12A_VELOCITY_LIMIT = 6.18
# MG90S camera tilt servo
MG90S_EFFORT_LIMIT = 0.18
MG90S_VELOCITY_LIMIT = 10.5


@configclass
class HexapodArticulationCfg(ArticulationCfg):
    """``ArticulationCfg`` plus the hardware joint order that HIMLoco's deploy export reads."""

    joint_sdk_names: list[str] = None


HEXAPOD_CFG = HexapodArticulationCfg(
    joint_sdk_names=JOINT_SDK_NAMES,
    spawn=sim_utils.UrdfFileCfg(
        asset_path=DEFAULT_URDF_PATH,
        fix_base=False,
        merge_fixed_joints=True,
        activate_contact_sensors=True,
        # Gains come from the actuators below.
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, _SPAWN_HEIGHT),
        # Zero pose = standing pose saved in Fusion.
        joint_pos={".*": 0.0},
        joint_vel={".*": 0.0},
    ),
    # The URDF leg limits (coxa +-1.05, femur/tibia +-1.57 rad) are placeholders; keep a margin.
    soft_joint_pos_limit_factor=0.9,
    actuators={
        # Kp matches the position actuators in hexapod_mjcf.xml (kp=20). The MJCF has no damping;
        # a small Kd is added here to keep the light leg links (17-81 g) from ringing.
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*_coxa_joint", ".*_femur_joint", ".*_tibia_joint"],
            effort_limit_sim=AX12A_EFFORT_LIMIT,
            velocity_limit_sim=AX12A_VELOCITY_LIMIT,
            stiffness=20.0,
            damping=0.5,
        ),
        "camera_tilt": ImplicitActuatorCfg(
            joint_names_expr=[CAMERA_TILT_JOINT_NAME],
            effort_limit_sim=MG90S_EFFORT_LIMIT,
            velocity_limit_sim=MG90S_VELOCITY_LIMIT,
            stiffness=2.0,
            damping=0.05,
        ),
    },
)
"""Configuration for the AX-12A hexapod spawned from its URDF."""
