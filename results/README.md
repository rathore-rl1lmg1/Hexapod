# Training results — flat-terrain velocity tracking

Run: `Isaac-Velocity-Flat-Hexapod-v0`, 4096 envs, HIMLoco PPO, reward set v3
(`rewards_cfg.py`: tracking std 0.1, tripod gait, `feet_stuck` + `feet_air_time`).
Trained 400 iterations, then resumed from `model_400.pt` up to iteration ~1890.

| Metric (iter ~1890) | Value |
|---|---|
| Mean episode reward | 32.4 |
| Episode length | 1000 / 1000 (no falls, all time-outs) |
| Lin-vel tracking error | 0.078 m/s |
| Yaw-rate tracking error | 0.35 rad/s |
| Policy noise std | 0.20 |

Full last-iteration values: [plots/final_metrics.json](plots/final_metrics.json).

![training curves](plots/training_curves.png)
![reward terms](plots/reward_terms.png)

## Checkpoint

`checkpoint/model_1800.pt` with the `agent.yaml`, `env.yaml` and `deploy.yaml` it was trained with.
Play it (exports TorchScript + `hexapod_policy.onnx` for `deploy/`):

```bash
./isaaclab.sh -p source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/hexapod_sft_based/play.py \
  --task Isaac-Velocity-Flat-Hexapod-Play-v0 --num_envs 16 --checkpoint /path/to/results/checkpoint/model_1800.pt
```
