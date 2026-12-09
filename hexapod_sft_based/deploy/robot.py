"""Joint mapping between the policy (simulation joint names and order) and the AX-12A servos.

Joint angles here are in the simulation's convention: radians, 0 = the standing pose of the URDF.
    angle = sign * (tick - zero_tick) * RAD_PER_TICK
``zero_tick`` and ``sign`` per joint come from ``calibration.yaml`` (written by ``calibrate.py``).
"""

from __future__ import annotations

import os

import numpy as np
import yaml

from ax12_bus import RAD_PER_TICK

HERE = os.path.dirname(os.path.abspath(__file__))
LEG_NAMES = ("lf", "lm", "lr", "rf", "rm", "rr")
# Leg by leg, coxa-femur-tibia: the order calibrate.py walks through.
LEG_JOINT_NAMES = [f"{leg}_{part}_joint" for leg in LEG_NAMES for part in ("coxa", "femur", "tibia")]


class _IgnorePythonTags(yaml.SafeLoader):
    """deploy.yaml is written by Isaac Lab with python/tuple and python/object tags; read them as plain data."""


def _construct_python(loader, tag_suffix, node):
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    return loader.construct_scalar(node)


_IgnorePythonTags.add_multi_constructor("tag:yaml.org,2002:python/", _construct_python)


def load_yaml(path: str) -> dict:
    with open(path) as file:
        return yaml.load(file, Loader=_IgnorePythonTags) or {}


def load_hardware(path: str | None = None) -> dict:
    return load_yaml(path or os.path.join(HERE, "hardware.yaml"))


def load_calibration(path: str | None = None) -> dict | None:
    path = path or os.path.join(HERE, "calibration.yaml")
    return load_yaml(path) if os.path.exists(path) else None


class JointMap:
    """Converts between servo ticks (in ``ids`` order) and joint angles (in ``joint_names`` order)."""

    def __init__(self, joint_names: list[str], hardware: dict, calibration: dict | None):
        self.joint_names = list(joint_names)
        servo_ids = hardware["servo_ids"]
        missing = [name for name in self.joint_names if name not in servo_ids]
        if missing:
            raise KeyError(f"hardware.yaml servo_ids has no entry for {missing}")
        self.ids = [int(servo_ids[name]) for name in self.joint_names]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("hardware.yaml servo_ids: two joints share a servo ID")

        limits = hardware["joint_limits"]
        self.lower = np.array([limits[name.split("_")[1]][0] for name in self.joint_names], dtype=np.float32)
        self.upper = np.array([limits[name.split("_")[1]][1] for name in self.joint_names], dtype=np.float32)

        self.calibrated = calibration is not None and all(name in calibration for name in self.joint_names)
        if self.calibrated:
            self.zero = np.array([calibration[name]["zero_tick"] for name in self.joint_names], dtype=np.float32)
            self.sign = np.array([calibration[name]["sign"] for name in self.joint_names], dtype=np.float32)
        else:
            self.zero = np.full(len(self.joint_names), 512.0, dtype=np.float32)
            self.sign = np.ones(len(self.joint_names), dtype=np.float32)

    def angles(self, ticks) -> np.ndarray:
        return (self.sign * (np.asarray(ticks, dtype=np.float32) - self.zero) * RAD_PER_TICK).astype(np.float32)

    def velocities(self, tick_speeds) -> np.ndarray:
        """Servo speeds (rad/s, increasing ticks positive) to joint velocities."""
        return (self.sign * np.asarray(tick_speeds, dtype=np.float32)).astype(np.float32)

    def ticks(self, angles) -> list[int]:
        angles = np.clip(np.asarray(angles, dtype=np.float32), self.lower, self.upper)
        return [int(round(t)) for t in self.zero + self.sign * angles / RAD_PER_TICK]
