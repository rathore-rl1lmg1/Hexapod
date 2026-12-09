"""Reward terms for the hexapod HIMLoco velocity tasks.

To tune: change the numbers in the TWEAK HERE block below; the class under it only wires them up.
Weight sign: + is a reward, - is a penalty, 0 switches a term off.
Joint terms only count the 18 leg joints.

Keep the name ``track_lin_vel_xy``: HIMLoco's speed curriculum (``lin_vel_cmd_levels``) reads that term.
"""

from himloco_lab.tasks.locomotion import mdp

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from . import hexapod_mdp
from .hexapod_cfg import FOOT_BODY_NAMES, FOOT_OFFSETS, LEG_JOINT_NAMES, LEG_NAMES, NOMINAL_BASE_HEIGHT

# =====================================================================================================
# TWEAK HERE
# =====================================================================================================

# ---- weights ----
W = dict(
    # task: follow the velocity command
    track_lin_vel_xy=1.0,
    track_ang_vel_z=0.5,
    # base motion
    base_linear_velocity=-2.0,  # vertical bouncing (z speed^2)
    base_angular_velocity=-0.05,  # roll/pitch rates^2
    flat_orientation_l2=-0.2,  # body tilt
    base_height_l2=-10.0,  # (height - NOMINAL_BASE_HEIGHT)^2
    # joints and actuation
    joint_acc=-1.0e-6,  # v2: -2.5e-7 (vibration)
    energy=-1.0e-3,  # sum |torque * joint speed|
    action_rate=-0.03,  # change of action between steps (v2: -0.01, vibration)
    smoothness=-0.03,  # second difference of actions (v2: -0.01, vibration)
    # feet
    feet_height_body=-0.1,  # swing feet away from SWING_FOOT_HEIGHT_B
    feet_gait=0.3,  # +1 per foot matching the tripod pattern (max 6) (v2: 0.1)
    feet_air_time=0.5,  # per landing: (air time - FEET_AIR_TIME_MIN); rewards real steps
    feet_stuck=-1.0,  # seconds a foot stays down or up past FEET_MAX_PHASE_TIME (3-up/3-down shuffle)
    feet_slide=-0.3,  # speed of planted feet (v2: -0.1, planted legs were sliding)
    # contacts and limits
    undesired_contacts=-1.0,  # coxa/femur touching the ground
    joint_pos_limits=-5.0,  # beyond 90 % of the URDF limits
    stand_still=-0.1,  # leave the default pose while the command is ~0
)

# ---- velocity tracking: reward = exp(-error^2 / std^2) ----
# Smaller std = stricter. Must be small compared with the commands (<= 0.3 m/s): with std 0.5 (Go2 value)
# standing still at 0.2 m/s still earned 85 % and the robot learned to stand (run 2026-12-08_19-21-28).
LIN_VEL_TRACKING_STD = 0.1  # m/s
ANG_VEL_TRACKING_STD = 0.5  # rad/s

# ---- gait ----
GAIT_PERIOD = 0.5  # s per full cycle (both tripods)
GAIT_STANCE_FRACTION = 0.5  # part of the cycle each foot is on the ground
# Tripod: lf, rm, lr step together, then rf, lm, rr. Order: lf lm lr rf rm rr.
TRIPOD_PHASE_OFFSETS = [0.0, 0.5, 0.0, 0.5, 0.0, 0.5]

# ---- feet ----
SWING_FOOT_CLEARANCE = 0.04  # m above standing height for swing feet
FOOT_CONTACT_FORCE = 1.0  # N, a foot counts as planted above this (feet_slide)
FEET_AIR_TIME_MIN = 0.15  # s, steps shorter than this are penalized by feet_air_time (swing is ~0.25 s)
FEET_MAX_PHASE_TIME = 0.5  # s, longest a foot may stay planted or lifted while walking (feet_stuck)

# ---- contacts ----
UNDESIRED_CONTACT_BODIES = [".*_coxa", ".*_femur"]
UNDESIRED_CONTACT_FORCE = 1.0  # N

# ---- standing ----
STAND_STILL_COMMAND = 0.1  # command norm below which stand_still applies

# =====================================================================================================
# Wiring (no tuning below)
# =====================================================================================================

CMD = "base_velocity"
LEG_JOINTS = SceneEntityCfg("robot", joint_names=list(LEG_JOINT_NAMES))
# Tibias (feet merged in) in LEG_NAMES order, as bodies of the robot and of the contact sensor.
FEET = SceneEntityCfg("robot", body_names=list(FOOT_BODY_NAMES), preserve_order=True)
FEET_CONTACT = SceneEntityCfg("contact_forces", body_names=list(FOOT_BODY_NAMES), preserve_order=True)
FOOT_OFFSET_LIST = [list(FOOT_OFFSETS[leg]) for leg in LEG_NAMES]
# Standing feet are NOMINAL_BASE_HEIGHT below the base, so swing target in the body frame:
SWING_FOOT_HEIGHT_B = -(NOMINAL_BASE_HEIGHT - SWING_FOOT_CLEARANCE)


@configclass
class HexapodRewardsCfg:
    """Hexapod velocity-tracking rewards. Weights and parameters come from the TWEAK HERE block."""

    # ---- task ----
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=W["track_lin_vel_xy"],
        params={"command_name": CMD, "std": LIN_VEL_TRACKING_STD},
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=W["track_ang_vel_z"],
        params={"command_name": CMD, "std": ANG_VEL_TRACKING_STD},
    )

    # ---- base motion ----
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=W["base_linear_velocity"])
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=W["base_angular_velocity"])
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=W["flat_orientation_l2"])
    base_height_l2 = RewTerm(
        func=mdp.base_height,
        weight=W["base_height_l2"],
        params={"target_height": NOMINAL_BASE_HEIGHT, "sensor_cfg": SceneEntityCfg("base_height_scanner")},
    )

    # ---- joints and actuation ----
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=W["joint_acc"], params={"asset_cfg": LEG_JOINTS})
    energy = RewTerm(func=mdp.energy, weight=W["energy"], params={"asset_cfg": LEG_JOINTS})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=W["action_rate"])
    smoothness = RewTerm(func=mdp.smoothness, weight=W["smoothness"])

    # ---- feet ----
    feet_height_body = RewTerm(
        func=hexapod_mdp.feet_height_body,
        weight=W["feet_height_body"],
        params={
            "asset_cfg": FEET,
            "foot_offsets": FOOT_OFFSET_LIST,
            "target_height": SWING_FOOT_HEIGHT_B,
            "command_name": CMD,
        },
    )
    feet_gait = RewTerm(
        func=mdp.feet_gait,
        weight=W["feet_gait"],
        params={
            "period": GAIT_PERIOD,
            "offset": TRIPOD_PHASE_OFFSETS,
            "threshold": GAIT_STANCE_FRACTION,
            "sensor_cfg": FEET_CONTACT,
            "command_name": CMD,
        },
    )
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=W["feet_air_time"],
        params={"sensor_cfg": FEET_CONTACT, "command_name": CMD, "threshold": FEET_AIR_TIME_MIN},
    )
    feet_stuck = RewTerm(
        func=hexapod_mdp.feet_stuck,
        weight=W["feet_stuck"],
        params={
            "sensor_cfg": FEET_CONTACT,
            "command_name": CMD,
            "max_time": FEET_MAX_PHASE_TIME,
            "command_threshold": STAND_STILL_COMMAND,
        },
    )
    feet_slide = RewTerm(
        func=hexapod_mdp.feet_slide,
        weight=W["feet_slide"],
        params={
            "sensor_cfg": FEET_CONTACT,
            "asset_cfg": FEET,
            "foot_offsets": FOOT_OFFSET_LIST,
            "contact_threshold": FOOT_CONTACT_FORCE,
        },
    )

    # ---- contacts and limits ----
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=W["undesired_contacts"],
        params={
            "threshold": UNDESIRED_CONTACT_FORCE,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=UNDESIRED_CONTACT_BODIES),
        },
    )
    joint_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=W["joint_pos_limits"], params={"asset_cfg": LEG_JOINTS})
    stand_still = RewTerm(
        func=mdp.stand_still_joint_deviation_l1,
        weight=W["stand_still"],
        params={"command_name": CMD, "command_threshold": STAND_STILL_COMMAND, "asset_cfg": LEG_JOINTS},
    )
    # Not used: applied_torque_limits only works with explicit actuators (the AX-12A model is implicit).
