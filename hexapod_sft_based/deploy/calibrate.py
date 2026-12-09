"""Hexapod hardware checks and calibration. Torque stays OFF in every mode: move the legs by hand.

    python calibrate.py ping        # every servo in hardware.yaml answers?
    python calibrate.py zero        # record the standing pose as joint angle 0 (writes calibration.yaml)
    python calibrate.py directions  # find each servo's direction (updates calibration.yaml)
    python calibrate.py read        # live joint angles with the current calibration
    python calibrate.py imu         # live projected gravity and gyro, to check the IMU mounting

Simulation conventions (from the URDF, the same on all six legs), used by ``directions``:
    coxa  +  the leg turns counter-clockwise, seen from above
    femur +  the foot lifts up
    tibia +  the foot swings outward, away from the body
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import yaml

from ax12_bus import RAD_PER_TICK, Ax12Bus
from imu import make_imu
from robot import HERE, LEG_JOINT_NAMES, JointMap, load_calibration, load_hardware

POSITIVE_MOTION = {
    "coxa": "turn the leg COUNTER-CLOCKWISE (seen from above)",
    "femur": "LIFT the foot UP",
    "tibia": "swing the foot OUTWARD (away from the body)",
}
CALIBRATION_FILE = os.path.join(HERE, "calibration.yaml")


def open_bus(hardware: dict, ids: list[int]) -> Ax12Bus:
    bus = Ax12Bus(hardware["port"], int(hardware["baudrate"]), ids)
    bus.set_torque(False)
    return bus


def save_calibration(data: dict) -> None:
    with open(CALIBRATION_FILE, "w") as file:
        file.write("# Written by calibrate.py. angle = sign * (tick - zero_tick) * 300deg/1023\n")
        yaml.safe_dump(data, file, sort_keys=False)
    print(f"Saved {CALIBRATION_FILE}")


def cmd_ping(hardware: dict) -> None:
    ids = [int(hardware["servo_ids"][n]) for n in LEG_JOINT_NAMES]
    bus = open_bus(hardware, ids)
    missing = bus.missing_ids()
    bus.close()
    if missing:
        print(f"NO ANSWER from servo IDs {missing}")
        sys.exit(1)
    print(f"All {len(ids)} servos answer.")


def cmd_zero(hardware: dict) -> None:
    joint_map = JointMap(LEG_JOINT_NAMES, hardware, None)
    bus = open_bus(hardware, joint_map.ids)
    print(
        "\nPut the robot in its STANDING POSE (the pose of the URDF/simulation: every joint at 0):\n"
        "  coxas pointing straight out from the body, femurs and tibias as in the CAD standing pose.\n"
        "Support the body on a box so the legs hang freely, and set each joint by hand.\n"
    )
    input("Press Enter to record ...")
    ticks, _ = bus.read()
    bus.close()
    old = load_calibration() or {}
    data = {
        name: {"zero_tick": int(tick), "sign": int(old.get(name, {}).get("sign", 1))}
        for name, tick in zip(LEG_JOINT_NAMES, ticks)
    }
    for name, tick in zip(LEG_JOINT_NAMES, ticks):
        print(f"  {name:16s} zero tick {tick}")
    save_calibration(data)


def cmd_directions(hardware: dict) -> None:
    calibration = load_calibration()
    if calibration is None:
        sys.exit("Run 'calibrate.py zero' first.")
    joint_map = JointMap(LEG_JOINT_NAMES, hardware, calibration)
    bus = open_bus(hardware, joint_map.ids)
    for index, name in enumerate(LEG_JOINT_NAMES):
        part = name.split("_")[1]
        input(f"\n{name}: hold the leg at its standing pose, then press Enter ...")
        start = bus.read()[0][index]
        print(f"  Now slowly {POSITIVE_MOTION[part]} by about 20 degrees and hold it.")
        tick = start
        deadline = time.time() + 15.0
        while time.time() < deadline:
            tick = bus.read()[0][index]
            if abs(tick - start) > 40:  # ~12 degrees
                break
            time.sleep(0.05)
        else:
            print("  Not enough movement in 15 s; sign left unchanged.")
            continue
        sign = 1 if tick > start else -1
        calibration[name]["sign"] = sign
        print(f"  ticks {start} -> {tick}: sign {sign:+d}")
    bus.close()
    save_calibration(calibration)


def cmd_read(hardware: dict) -> None:
    calibration = load_calibration()
    joint_map = JointMap(LEG_JOINT_NAMES, hardware, calibration)
    if not joint_map.calibrated:
        print("(not calibrated: angles assume tick 512 = 0 and positive = increasing ticks)")
    bus = open_bus(hardware, joint_map.ids)
    try:
        while True:
            ticks, _ = bus.read()
            angles = joint_map.angles(ticks)
            lines = []
            for leg in range(6):
                parts = [
                    f"{LEG_JOINT_NAMES[3 * leg + k].split('_')[1]} {angles[3 * leg + k]:+.2f}" for k in range(3)
                ]
                lines.append(f"{LEG_JOINT_NAMES[3 * leg][:2]}: " + "  ".join(parts))
            print("\033[H\033[J" + "joint angles (rad), Ctrl+C to quit\n" + "\n".join(lines), flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        bus.close()


def cmd_imu(hardware: dict) -> None:
    imu = make_imu(hardware["imu"])
    print(
        "Expected: level -> gravity (0, 0, -1); front tipped down -> x > 0; right side tipped down -> y < 0;\n"
        "turning left (counter-clockwise from above) -> gyro z > 0. If not, fix imu.rotation in hardware.yaml."
    )
    try:
        while True:
            gyro, gravity = imu.read()
            print(f"\rgravity {np.round(gravity, 2)}   gyro {np.round(gyro, 2)} rad/s     ", end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("ping", "zero", "directions", "read", "imu"))
    parser.add_argument("--hardware", default=None, help="hardware.yaml (default: next to this script)")
    args = parser.parse_args()
    hardware = load_hardware(args.hardware)
    {"ping": cmd_ping, "zero": cmd_zero, "directions": cmd_directions, "read": cmd_read, "imu": cmd_imu}[args.mode](
        hardware
    )


if __name__ == "__main__":
    print(f"(AX-12A resolution: {np.degrees(RAD_PER_TICK):.2f} deg per tick)")
    main()
