# Running a trained policy on the real hexapod

This folder runs on the robot's onboard computer (e.g. a Raspberry Pi). It does not need Isaac Lab, a GPU or
PyTorch: the policy runs with `onnxruntime`, the servos through the Dynamixel SDK.

| File | What it does |
|---|---|
| `hardware.yaml` | Serial port, servo ID of each joint, joint limits, servo settings, IMU type and mounting. **Edit this.** |
| `calibrate.py` | Checks the servos and IMU, and records each joint's zero and direction into `calibration.yaml`. |
| `deploy.py` | The 50 Hz control loop: sensors → observation → policy → servo targets, with keyboard control. |
| `ax12_bus.py` | AX-12A Protocol 1.0 bus: reads position + speed of every servo, writes all goals in one sync write. |
| `imu.py` | IMU → body-frame gyro and projected gravity (BNO055 included; add your own IMU here). |
| `robot.py` | Joint mapping between the policy's joint order and the servos, and config loading. |

## 1. Install (on the robot)

```bash
pip install numpy pyyaml onnxruntime dynamixel-sdk pyserial
pip install adafruit-circuitpython-bno055      # only for the BNO055 IMU
sudo usermod -aG dialout $USER                 # serial access; log out and in again
```

Copy this `deploy/` folder to the robot.

## 2. Describe your robot in `hardware.yaml`

- `port`: the U2D2 / USB adapter, e.g. `/dev/ttyUSB0`.
- `servo_ids`: the ID of the servo at each joint. **The defaults (1-18, leg by leg) are placeholders.**
- `imu`: `type: bno055` (or `none` for bench tests only), and `rotation` from the IMU's axes to the robot's
  (x forward, y left, z up).

Then check that every servo answers:

```bash
python calibrate.py ping
```

## 3. Calibrate (torque stays off; you move the legs by hand)

Put the body on a box so the legs hang freely.

```bash
python calibrate.py zero         # set every joint to the standing pose, press Enter
python calibrate.py directions   # for each joint, move it the way the prompt says
python calibrate.py read         # check: standing pose reads ~0 everywhere, lifting a foot makes femur > 0
python calibrate.py imu          # check: level = (0, 0, -1), front down -> x > 0, right down -> y < 0
```

The standing pose is the simulation's default pose (all joints 0, the pose of the CAD/URDF). The directions are
the simulation's: **coxa +** turns the leg counter-clockwise seen from above, **femur +** lifts the foot,
**tibia +** swings the foot outward. `zero` and `directions` write `calibration.yaml`.

## 4. Get the policy from training

On the training PC, `play.py` exports the policy; copy two files from the run folder to the robot:

```
logs/himloco_rsl_rl/hexapod_flat/<run>/exported/hexapod_policy.onnx
logs/himloco_rsl_rl/hexapod_flat/<run>/params/deploy.yaml
```

`deploy.yaml` holds the joint order, default pose, observation scales, action scale and history length the
policy was trained with; `deploy.py` builds its observation from it.

## 5. Run

Always in this order:

```bash
# a) no hardware at all: checks the files and the loop on any computer
python deploy.py --policy hexapod_policy.onnx --deploy_cfg deploy.yaml --fake

# b) dry run on the robot: reads servos and IMU, runs the policy, prints the targets; nothing moves
python deploy.py --policy hexapod_policy.onnx --deploy_cfg deploy.yaml

# c) torque on, robot held in the air first, then on the ground
python deploy.py --policy hexapod_policy.onnx --deploy_cfg deploy.yaml --execute
```

With `--execute` the robot holds its current pose, stands up over 3 s, and waits.

| Key | Action |
|---|---|
| `p` | start walking |
| `space` | stop: back to the standing pose |
| `w` / `s` | forward / backward speed ±0.05 m/s |
| `a` / `d` | left / right speed ±0.05 m/s |
| `q` / `e` | turn left / right ±0.2 rad/s |
| `z` | zero the command |
| `x` | quit: return to standing, torque off (`--keep_torque` to keep it on) |

Commands are clamped to the ranges the policy was trained with (in `deploy.yaml`). `--vx/--vy/--wz` set the
starting command.

The status line shows the loop time. **It must stay under 20 ms**: the policy was trained at 50 Hz. Reading 18
servos one by one is the slow part; set each servo's *Return Delay Time* to 0 and use 1 Mbps if it is over.

## Safety

- First runs with the robot on a stand, feet off the ground, and a hand on the power switch.
- Every target is clamped to `joint_limits` and may change by at most `max_target_step` (0.2 rad) per step.
- Lower `torque_limit` in `hardware.yaml` for the first tests.
- Never walk with `imu: type: none`; the policy needs the real body orientation.

## Sim-to-real notes

- The AX-12A's own position controller (compliance margin/slope) is not the PD controller of the simulation
  (Kp 20, Kd 0.5); expect differences in stiffness. Tune `compliance_slope` (smaller = stiffer).
- Joint velocities come from the servos' present-speed register (`velocity_source: servo`), which is coarse.
  Training adds ±1.5 rad/s of noise to them, so this is usually fine; `diff` derives them from positions
  instead.
