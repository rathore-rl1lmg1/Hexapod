# 18-DoF Hexapod: design, deep-RL locomotion, and hardware

A six-legged walking robot that I designed, built, and taught to walk with deep reinforcement learning:
CAD design → URDF → GPU simulation in Isaac Lab → PPO training → deployment on the real robot.

<p align="center">
  <img src="media/cad_render.png" width="32%" alt="CAD render">
  <img src="media/hardware_v1.png" width="32%" alt="Hardware, first build">
  <img src="media/hardware_v2.png" width="32%" alt="Hardware with lidar and depth camera">
</p>

<p align="center">
  <a href="https://drive.google.com/file/d/1DUB4dmvFPYCV4HGdAFqwwYLsrDIgPy2I/view?usp=drivesdk"><b>▶ Watch the hexapod walking on hardware (video)</b></a>
</p>

## 1. Robot design

- **18 degrees of freedom:** six legs (`lf, lm, lr, rf, rm, rr`), each a 3-joint chain: coxa (yaw), femur
  and tibia.
- **Actuators:** 18 Dynamixel AX-12A smart servos (position control, ~1.5 N·m, ~6.2 rad/s), daisy-chained on
  a serial bus.
- **Structure:** 3D-printed legs with lattice (truss) cut-outs to keep them light and stiff, pointed feet,
  and a two-plate body that holds the electronics and battery.
- **Mass:** about 2.8 kg; body height ≈ 9 cm above the feet in the standing pose.
- **Electronics:** an onboard computer (a Raspberry Pi on the first build), servo power/communication boards,
  and a battery inside the body. The later build adds a 2D lidar and an Intel RealSense D415 depth camera
  on a tilting mount for perception.
- **CAD → simulation:** the robot was modelled in Fusion and exported to a URDF with meshes, masses and
  inertias ([`urdf/hexapod_urdf_package`](urdf/hexapod_urdf_package)), plus an MJCF version.

## 2. Simulation (Isaac Lab)

The URDF is loaded directly into Isaac Sim (`hexapod_sft_based/hexapod_cfg.py`) with AX-12A-like actuator
gains and limits. Thousands of copies train in parallel on one GPU, on:

- **flat ground**, and
- **rough terrain**: slopes, stairs, and random ground, scaled down from a quadruped terrain set to the
  hexapod's size.

## 3. Learning to walk with deep RL

The controller is a neural network policy trained with **PPO** in the
[HIMLoco](https://github.com/OpenRobotLab/HIMLoco) style (Hybrid Internal Model):

- **Observations (what runs on the robot):** only proprioception: velocity command, IMU angular velocity and
  gravity direction, 18 joint positions and velocities, and the previous action. The last 6 steps are stacked.
- **Estimator:** from that history it predicts the body velocity and a latent description of the terrain and
  dynamics, so the robot needs no velocity sensor or terrain map at run time.
- **Critic (training only):** additionally sees privileged data: true velocity, external pushes, and a height
  map of the ground.
- **Actions:** joint position targets for all 18 servos at 50 Hz.
- **Domain randomization** for sim-to-real: friction, payload mass, centre of mass, pushes and external
  forces, and initial joint offsets.
- **Rewards:** track the commanded velocity and turn rate; keep the body level at its standing height; a
  tripod gait (`lf, rm, lr` then `rf, lm, rr`); real foot lifts and no foot dragging or sliding; and smooth,
  low-energy joint motion. Every weight is in one tunable block at the top of
  [`rewards_cfg.py`](hexapod_sft_based/rewards_cfg.py).

The PPO implementation (`hexapod_sft_based/ppo/`) is written for this robot: rollout storage with GAE,
adaptive-KL learning rate, the estimator update, and a TorchScript/ONNX exporter for deployment.

**Lesson learned while training:** the first policy learned to stand still. The velocity-tracking reward had
been copied from a quadruped that walks at 1-2 m/s; at the hexapod's 0.2 m/s, standing still already earned
85 % of it. Narrowing the tracking kernel to the robot's speed scale fixed it. In a later run the robot
shuffled with three legs always down and three always up, which led to the foot air-time and stuck-foot
terms.

**Results** ([details](results/README.md)): after ~1,900 iterations the policy tracks speed commands with
0.078 m/s mean error, never falls (every episode runs the full 1000 steps) and reaches a mean episode reward
of 32.4. The checkpoint `results/checkpoint/model_1800.pt` is included.

<p align="center"><img src="media/sim_walk.gif" width="60%" alt="Trained policy walking in simulation"><br>
  <sub>Checkpoint 1900 walking in Isaac Lab (random 0.2 m/s commands). Full video: <a href="media/sim_walk_model1900.mp4">sim_walk_model1900.mp4</a></sub></p>

<p align="center"><img src="results/plots/training_curves.png" width="80%" alt="Training curves"></p>

## 4. On hardware

The deploy code in [`hexapod_sft_based/deploy/`](hexapod_sft_based/deploy) runs the policy on the robot's
onboard computer with only `onnxruntime` and the Dynamixel SDK (no Isaac Lab, no GPU):

1. **Export:** `play.py` writes the estimator + actor as one ONNX file (`hexapod_policy.onnx`); training writes
   `deploy.yaml` with the joint order, default pose and observation/action scales.
2. **Calibrate:** `calibrate.py` records each servo's zero at the standing pose and its direction against the
   simulation's conventions, and checks the IMU mounting.
3. **Run:** `deploy.py` runs the 50 Hz loop: read the 18 servos and the IMU, build the same 63-value
   observation as in simulation, stack 6 steps, run the policy, sync-write the 18 position targets. Keyboard
   commands set the walking speed and turn rate. Safety: joint limits, a per-step target rate limit, a
   dry-run mode and a fake-hardware mode.

<p align="center">
  <a href="https://drive.google.com/file/d/1DUB4dmvFPYCV4HGdAFqwwYLsrDIgPy2I/view?usp=drivesdk"><img src="media/hardware_v2.png" width="45%" alt="Hardware test video: click to play"></a><br>
  <sub>Hardware test: click the image to play the video (Google Drive)</sub>
</p>

## Repository layout

| Path | Contents |
|---|---|
| [`hexapod_sft_based/`](hexapod_sft_based) | Isaac Lab task package: robot and scene configs, flat and rough environments, rewards, PPO, `train.py`, `play.py`, and `deploy/` for the real robot. Its [README](hexapod_sft_based/README.md) is the full technical reference. |
| [`urdf/hexapod_urdf_package/`](urdf/hexapod_urdf_package) | Robot URDF, MJCF, STL meshes and a mass/inertia report. |
| [`results/`](results) | Training curves, final metrics and the trained checkpoint. |
| [`media/`](media) | Photos and renders. |

## Quick start

Requires [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and
[himloco_lab](https://github.com/OpenRobotLab/HIMLoco). Copy the package into Isaac Lab and point it at the URDF:

```bash
cp -r hexapod_sft_based <IsaacLab>/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/
export HEXAPOD_URDF_PATH=$PWD/urdf/hexapod_urdf_package/hexapod.urdf
cd <IsaacLab>
H=source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/hexapod_sft_based

# look at the robot
./isaaclab.sh -p $H/spawn.py

# train (flat ground, 4096 robots)
./isaaclab.sh -p $H/train.py --task Isaac-Velocity-Flat-Hexapod-v0 --headless

# watch the newest policy; 16 robots walking in random directions
./isaaclab.sh -p $H/play.py --num_envs 16 --random_speed 0.15
```

## License

Apache License 2.0, see [LICENSE](LICENSE). Copyright 2026 [rathore-rl1lmg1](https://github.com/rathore-rl1lmg1).
