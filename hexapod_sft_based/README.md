# AX-12A Hexapod in Isaac Lab

Simulate the 18-DoF AX-12A hexapod in Isaac Sim and train it to walk on flat ground and rough terrain
with HIMLoco-style PPO.

## Files

| File | What it is |
| --- | --- |
| `hexapod_cfg.py` | `HEXAPOD_CFG`: the robot (`ArticulationCfg`), spawned directly from `hexapod.urdf`. Also defines the joint and body name constants. |
| `hexapod_scene_cfg.py` | `HexapodFlatSceneCfg` (flat plane) and `HexapodRoughSceneCfg` (HIMLoco terrain scaled to the hexapod), each with the robot, a contact sensor and a light. |
| `spawn.py` | Script that opens the sim, spawns one or more hexapods on the chosen terrain and holds the standing pose. |
| `rough_env_cfg.py` | `HexapodRoughEnvCfg`: HIMLoco velocity task on the scaled HIMLoco terrain. Subclasses HIMLoco's Go2 `RobotEnvCfg`. |
| `flat_env_cfg.py` | `HexapodFlatEnvCfg`: the same task on flat ground. |
| `rewards_cfg.py` | `HexapodRewardsCfg`: every reward term and weight for both tasks. |
| `hexapod_mdp.py` | Hexapod versions of the swing-foot height and foot-slip rewards, which locate the feet using the URDF foot offsets. |
| `agents/himloco_rsl_rl_cfg.py` | HIMLoco runner settings (actor-critic, estimator, PPO) for both tasks. |
| `ppo/` | The hexapod's own PPO: `algorithm.py` (`HexapodPPO`), `storage.py` (rollout buffer, GAE) and `runner.py` (`HexapodPPORunner`). |
| `agents/hexapod_ppo_cfg.py` | Settings for `ppo/` (same values as the HIMLoco config). |
| `train.py` | Trains a task with `ppo/`. See [Train](#train). |
| `play.py` | Plays a trained policy, with optional fixed commands, and exports it. See [Play](#play). `ppo/export.py` holds the TorchScript export it uses. |
| `deploy/` | Runs a trained policy on the real robot (AX-12A servos + IMU), with calibration tools. No Isaac Lab needed. See [deploy/README.md](deploy/README.md). |
| `__init__.py` | Registers the four gym tasks listed in [Velocity tasks](#velocity-tasks-training-and-playing). |

## Requirements

1. **Isaac Lab installed.** Run the commands below from the IsaacLab root, using `./isaaclab.sh -p` or the
   Isaac Lab conda env's `python`.
2. **The hexapod URDF.** By default the config loads
   `~/Documents/urdf/hexapod_urdf_package/hexapod.urdf`, with its `meshes/` folder next to it. To use a URDF
   somewhere else, point to it with an environment variable:
   ```bash
   export HEXAPOD_URDF_PATH=/path/to/hexapod_urdf_package/hexapod.urdf
   ```
3. **himloco_lab, needed for training and for `spawn.py --terrain rough`.**
   The tasks use HIMLoco's env class, runner and terrain generator.
   If it isn't installed yet, run this from the IsaacLab root:
   ```bash
   python -m pip install -e himloco_lab/source/himloco_lab
   ```

## Run it

From the IsaacLab root:

```bash
# Flat ground, one hexapod
./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/hexapod_sft_based/spawn.py --terrain flat

# Flat ground, 9 hexapods in a grid 0.6 m apart
./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/hexapod_sft_based/spawn.py --terrain flat --num_envs 9

# HIMLoco rough terrain scaled to the hexapod, 16 hexapods
./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/hexapod_sft_based/spawn.py --terrain rough --num_envs 16
```

Options:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--terrain {flat,rough,rough_go2}` | `flat` | `flat`: flat plane. `rough`: HIMLoco terrain scaled to the hexapod. (`rough_go2`, HIMLoco's unscaled Go2 terrain, is also accepted.) |
| `--num_envs N` | `1` | Number of hexapods. |
| `--env_spacing M` | `0.6` | Distance between hexapods on flat ground, in metres. On rough terrain, robots are placed on the terrain tiles instead. |
| `--reset_interval S` | `10` | Respawn every S seconds of sim time (`0` = never). |
| `--max_steps N` | `0` | Quit after N physics steps (`0` = run until you close the window). |
| `--headless`, `--device cpu`, ... | | Standard Isaac Lab `AppLauncher` flags. |

The first launch takes a few minutes while Isaac Sim converts the URDF to USD and compiles shaders. Later
launches are faster.

On startup the script prints the joint names, the body names and the total mass. After each respawn it
prints the base height of every robot. On flat ground that height should settle near **0.09 m**.

## Velocity tasks: training and playing

Both tasks use the same setup as HIMLoco's Go2 task, scaled to this robot. They use HIMLoco's environment
class (`HimlocoManagerBasedRLEnv`), so they need himloco_lab, and they do **not** work with Isaac Lab's stock
`rsl_rl` scripts.

| Task ID | Ground |
| --- | --- |
| `Isaac-Velocity-Flat-Hexapod-v0` | Flat ground: a generated flat mesh, so the height scan still works and the inputs match the rough task |
| `Isaac-Velocity-Rough-Hexapod-v0` | HIMLoco terrain scaled to the hexapod, with terrain and speed curricula |
| `...-Play-v0` versions of both | 64 robots walking straight ahead at 0.2 m/s, without randomization |

All commands below run from the IsaacLab root.

### Before you train

1. **Check the GPU.** `nvidia-smi` must list the GPU. If it prints "Driver/library version mismatch",
   reboot first (see [Troubleshooting](#troubleshooting)).
2. **Optional: a quick test without the GPU.** This runs 3 iterations with 8 robots on the CPU. It
   only checks that everything loads and steps; it is far too slow for real training.
   ```bash
   ./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/hexapod_sft_based/train.py --task Isaac-Velocity-Flat-Hexapod-v0 --headless --device cpu \
       --num_envs 8 --max_iterations 3 --experiment_name hexapod_test
   rm -rf logs/himloco_rsl_rl/hexapod_test
   ```

### Train

Start on flat ground, then move to rough terrain:

```bash
./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/hexapod_sft_based/train.py --task Isaac-Velocity-Flat-Hexapod-v0 --headless     # 5000 iterations
./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/hexapod_sft_based/train.py --task Isaac-Velocity-Rough-Hexapod-v0 --headless    # 15000 iterations
```

`--headless` runs without a window, which is much faster. Leave it out to watch the robots train.

| Flag | What it does |
| --- | --- |
| `--num_envs N` | Number of robots (default 4096). Lower it if the GPU runs out of memory. |
| `--max_iterations N` | Number of PPO iterations (defaults: flat 5000, rough 15000). |
| `--seed N` | Random seed (`-1` = random). |
| `--run_name NAME` | Added to the run folder name, e.g. `2026-12-08_18-00-00_NAME`. |
| `--experiment_name NAME` | Log folder under `logs/himloco_rsl_rl/` (defaults: `hexapod_flat`, `hexapod_rough`). |
| `--resume`, `--load_run RUN`, `--checkpoint FILE` | Continue a run. Defaults to the newest run and its newest checkpoint. |
| `--logger {tensorboard,wandb,neptune}` | Where to log (default tensorboard). |
| `--device cpu` and other `AppLauncher` flags | Standard Isaac Lab flags. |

Each run is saved in `logs/himloco_rsl_rl/<experiment>/<date>_<time>[_<run_name>]/`:

| File | Contents |
| --- | --- |
| `model_<iteration>.pt` | Checkpoints, every 100 iterations and at the end. |
| `params/env.yaml`, `params/agent.yaml`, `params/*_env_cfg.py` | The exact settings of the run. |
| `params/deploy.yaml` | Joint order, gains, default pose and observation settings for the real robot. |
| `events.out.tfevents.*` | TensorBoard logs. |

**Watching progress:**
```bash
tensorboard --logdir logs/himloco_rsl_rl
```
Look at:
- `Train/mean_reward` and `Train/mean_episode_length`: these should rise. An episode lasts at most 20 s,
  which is 1000 steps.
- `Episode_Reward/track_lin_vel_xy`: how well the robot follows the speed command.
- `Episode_Termination/base_contact`: how often the robot falls. This should go down.
- On rough terrain, `Curriculum/terrain_levels`: this should climb as the robots reach harder terrain.

**Resuming a run:**
```bash
./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/hexapod_sft_based/train.py --task Isaac-Velocity-Flat-Hexapod-v0 --headless --resume                # newest run
./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/hexapod_sft_based/train.py --task Isaac-Velocity-Flat-Hexapod-v0 --headless --resume \
    --load_run 2026-12-08_18-00-00 --checkpoint model_2000.pt                                           # a given one
```
A resumed run is saved as a new run folder, and the iteration count carries on from the checkpoint.

**Starting rough training from a flat policy:** both tasks have the same inputs and outputs, so a flat
checkpoint loads into the rough task. Point `--experiment_name` at the flat folder to find the checkpoint:
```bash
./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/hexapod_sft_based/train.py --task Isaac-Velocity-Rough-Hexapod-v0 --headless --resume \
    --experiment_name hexapod_flat --load_run <flat run folder> --run_name rough_from_flat
```
The new run is saved under `hexapod_flat/`, so play it with `--experiment_name hexapod_flat` too.

### Play

```bash
# Newest flat run: 64 robots walking forward at 0.2 m/s
./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/hexapod_sft_based/play.py --task Isaac-Velocity-Flat-Hexapod-Play-v0

# Rough terrain, 8 robots, 0.15 m/s forward while turning left at 0.5 rad/s
./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/hexapod_sft_based/play.py --task Isaac-Velocity-Rough-Hexapod-Play-v0 --num_envs 8 --lin_vel_x 0.15 --ang_vel_z 0.5

# A given checkpoint, recorded to a 10 s video
./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/hexapod_sft_based/play.py --task Isaac-Velocity-Flat-Hexapod-Play-v0 \
    --load_run 2026-12-08_18-00-00 --checkpoint model_5000.pt --video --video_length 500 --headless
```

If you pass a training task name, `play.py` switches to its `-Play` version. It loads the newest run of the
task's experiment unless you choose one.

| Flag | What it does |
| --- | --- |
| `--load_run`, `--checkpoint` | Which run or checkpoint to load; default is the newest. `--checkpoint` also takes a full path to a `.pt` file. |
| `--experiment_name NAME` | Look for runs in `logs/himloco_rsl_rl/NAME`. |
| `--num_envs N` | Number of robots (default 64). |
| `--lin_vel_x`, `--lin_vel_y`, `--ang_vel_z` | One fixed command for every robot: forward and sideways speed in m/s (left is +), turning rate in rad/s (left is +). The speed curriculum is turned off, so the command stays as given. |
| `--print_every S` | Print robot 0's commanded and measured velocity, and its base height, every S seconds (default 2; 0 = never). |
| `--real-time` | Slow the sim down to real time. |
| `--video`, `--video_length N` | Record N steps (50 = 1 s) to `<run>/videos/play`, then quit. |
| `--no_export` | Don't write the exported policy. |

Every time it runs, it also exports the policy to `<run>/exported/`, for running on the real robot:
- `policy.pt`: TorchScript; observation history in (6 steps × 63 values, newest first), 18 joint targets out.
- `encoder.onnx` and `policy.onnx`: the estimator and the actor as separate files. `encoder.onnx` takes the
  history and returns velocity plus a 16-value latent. `policy.onnx` takes [current step, velocity, latent].

The actions are offsets from the default pose, scaled by 0.25 rad, in the order of `LEG_JOINT_NAMES`.
`params/deploy.yaml` maps them to the servo order.

### Which scripts to use

This folder has its own `train.py` and `play.py`, which use the hexapod's PPO (`ppo/`). HIMLoco's scripts
also work with these tasks:

```bash
./isaaclab.sh -p himloco_lab/scripts/himloco_rsl_rl/train.py --task Isaac-Velocity-Flat-Hexapod-v0 --headless
./isaaclab.sh -p himloco_lab/scripts/himloco_rsl_rl/play.py  --task Isaac-Velocity-Flat-Hexapod-Play-v0
```

Both trainers save to the same folders in the same checkpoint format, so either play script can play
either trainer's runs. Use this folder's `play.py` for exporting, though: HIMLoco's `policy.pt` export
assumes the Go2's 45 values per step, so for the hexapod (63 values) the file fails as soon as it runs.
Its ONNX files are fine.

**The hexapod PPO (`ppo/`)** uses the same networks as HIMLoco (`HIMActorCritic`: history estimator, actor
and critic). It also uses the same update: clipped PPO, an adaptive learning rate, and the estimator trained
on every mini-batch. Its code lives in this folder, so you can change the algorithm without touching
himloco_lab. It differs from HIMLoco's `HIMPPO` in two ways:

- The logged estimation and swap losses are averaged over the whole update (HIMLoco logs only the last
  mini-batch). KL, entropy and clip fraction are also logged, under `Policy/`.
- `estimator_learning_rate` in `agents/hexapod_ppo_cfg.py` can give the estimator a fixed learning rate.
  The default, `None`, follows the PPO learning rate, as HIMLoco does.

### What the networks see

**Actor (`policy` group):** proprioception only, so it can run on the real robot. Each step has 63 values:

| Term | Size | Scale |
| --- | --- | --- |
| velocity command (vx, vy, yaw rate) | 3 | 1 |
| base angular velocity (IMU gyro) | 3 | 0.25 |
| projected gravity (IMU orientation) | 3 | 1 |
| leg joint positions minus default | 18 | 1 |
| leg joint velocities | 18 | 0.05 |
| last action | 18 | 1 |

The runner stacks the current step and the 5 before it (`history_length = 5`, 378 values). From that
history the **estimator** predicts the base linear velocity (3) and a 16-dimensional latent. The estimator
is trained to match the true velocity and, by contrastive learning, an encoding of the next step. The actor
network receives `[current step (63), estimated velocity (3), latent (16)]`.

**Critic (`critic` group):** privileged, used only in training. It gets the 63 policy values in the same
order, then:
- the true base linear velocity (scale 2.0)
- the external force on the base
- a 0.8 × 0.6 m height scan at 5 cm spacing (17 × 13 points, scale 5.0)

Keep this order: the estimator reads the true velocity from the position right after the policy values.

### Actions, rewards and the rest

- **Actions:** position targets for the 18 leg joints, scale 0.25 rad around the default pose, at 50 Hz.
  The camera tilt holds its default.
- **Commands:** HIMLoco's level-based command. Forward speed starts at ±0.2 m/s and a curriculum widens it
  to ±0.3 m/s. Sideways speed is ±0.15 m/s and turning ±1 rad/s.
- **Rewards** (all in `rewards_cfg.py`):
  - velocity tracking
  - vertical-velocity and roll/pitch-rate penalties
  - flat orientation
  - joint acceleration, energy, action rate and smoothness
  - base height above the terrain (target 0.09 m)
  - swing-foot height: feet pushed to 4 cm above standing height (`hexapod_mdp.py`, because the feet are
    merged into the tibias)
  - tripod gait (`feet_gait`): lf/rm/lr and rf/lm/rr alternate, one cycle every 0.5 s
  - real steps (`feet_air_time`) and no foot held down or up too long (`feet_stuck`, `hexapod_mdp.py`)
  - foot slip (`feet_slide`): speed of planted feet at the contact point (`hexapod_mdp.py`)
  - coxa or femur touching anything (`undesired_contacts`)
  - leg joints past their soft limits (`joint_pos_limits`)
  - drift from the default pose when the command is ~zero (`stand_still`)

  To let the policy pick its own gait, set `self.rewards.feet_gait = None` in an env config's `__post_init__`.

  All weights and parameters are in the TWEAK HERE block at the top of `rewards_cfg.py`.
- **Randomization:** friction 0.2–1.25, base mass −0.2 to +0.4 kg, base CoM ±1 cm, periodic external
  forces ±5 N, pushes ±0.3 m/s, leg joints ±0.1 rad at reset.
- **Terminations:** `base_link` or `camera_mount` touching the ground, leaving the terrain, or the 20 s
  time-out.

### Real-robot joint order

The deploy config maps simulation joints to the servo order in `JOINT_SDK_NAMES` (`hexapod_cfg.py`). It
assumes one leg at a time in the order lf, lm, lr, rf, rm, rr (coxa, femur, tibia within each leg), then
the camera tilt. Change it to match your servo IDs.

## Using the configs in your own code

```python
from isaaclab_tasks.manager_based.locomotion.hexapod_sft_based.hexapod_cfg import HEXAPOD_CFG
from isaaclab_tasks.manager_based.locomotion.hexapod_sft_based.hexapod_scene_cfg import (
    HexapodFlatSceneCfg,
    HexapodRoughSceneCfg,
)

scene_cfg = HexapodRoughSceneCfg(num_envs=64, env_spacing=0.6)
# or in an env cfg:  robot = HEXAPOD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
```

Import these only after `AppLauncher` has started the app, as `spawn.py` does.

## Robot model

- **Frames:** x points forward (the lidar side), y points left, z points up. Units are metres.
- **Legs:** `lf, lm, lr, rf, rm, rr` (left/right × front/middle/rear). Each leg has three joints:
  `<leg>_coxa_joint` (yaw), `<leg>_femur_joint` and `<leg>_tibia_joint`. There is also a
  `camera_tilt_joint` for the D415 mount.
- **Default pose:** every joint at 0. This is the standing pose saved in Fusion, with the femurs at 20°.
  The base is 0.0901 m above the feet in this pose. Robots spawn 2 cm higher and drop onto the ground.
- **Mass:** about 2.81 kg in total.
- **Actuators** (`ImplicitActuatorCfg`, position control):

  | Group | Joints | Kp | Kd | Effort limit | Velocity limit |
  | --- | --- | --- | --- | --- | --- |
  | `legs` (AX-12A) | 18 leg joints | 20 | 0.5 | 1.5 N·m | 6.18 rad/s |
  | `camera_tilt` (MG90S) | `camera_tilt_joint` | 2 | 0.05 | 0.18 N·m | 10.5 rad/s |

  Kp matches `hexapod_mjcf.xml`. Kd is not in the MJCF and was added here for damping.
- **Feet:** on import, the fixed `*_foot` links and the camera frame links are merged into their parent
  links (`merge_fixed_joints=True`). The 8 mm foot collision spheres therefore belong to the `*_tibia`
  bodies, so use `.*_tibia` (`FOOT_BODY_REGEX`) for foot contacts, feet-air-time rewards and similar terms.
- **Joint limits:** the URDF's leg limits are placeholders. The config only uses 90% of their range
  (`soft_joint_pos_limit_factor=0.9`).

## Rough terrain

`HexapodRoughSceneCfg` (`HEXAPOD_HIMLOCO_TERRAINS_CFG`) is HIMLoco's terrain scaled down to the hexapod
(about a third of the Go2's height). It is laid out as 10 difficulty rows (row 0 is the easiest) × 20
columns of 4 m tiles, with a 1.5 m flat platform in the middle of each:

| Sub-terrain | Range |
| --- | --- |
| Slopes | 0–0.4 |
| Noisy slopes | 0.5–3 cm noise |
| Stairs up and down | 2–13 cm risers, 0.25 m treads |
| Discrete obstacles | 2–6 cm high, 0.25–0.6 m wide |

The 13 cm stair limit is the most this design can climb (see [Stairs](#stairs)).

## Stairs

From a static analysis of the URDF (no training), the tallest stair riser this design can climb is
**13 cm** on 0.25 m treads (`HEXAPOD_MAX_STAIR_HEIGHT`). Ordinary building stairs have 15–19 cm risers, so
the hexapod as designed **cannot climb a typical staircase**. Above 13 cm, the legs can't find footholds
that reach the step and keep the femur and tibia clear of the step edges.

Torque is the other limit. Standing on three legs, each femur servo already holds about 1.1 N·m, 73% of the
AX-12A's 1.5 N·m stall torque. Climbing 13 cm steps needs 1.0–1.2 N·m, so the servos will run hot.

Longer tibias, slimmer leg links near the foot, a lighter body or stronger servos (e.g. the MX-28 at
2.5 N·m) would raise both limits.

## Troubleshooting

- **`No module named 'himloco_lab'`:** install it (Requirements, step 3), or use `--terrain flat`.
- **`FileNotFoundError` for the URDF:** check `HEXAPOD_URDF_PATH`, and make sure `meshes/` is next to the
  URDF.
- **CUDA / NVML "driver/library version mismatch":** the NVIDIA driver was updated but the machine hasn't
  restarted since. Reboot, then check that `nvidia-smi` works.
