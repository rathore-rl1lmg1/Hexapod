# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Settings for the hexapod's own PPO (``ppo/``), used by ``train.py`` in this folder.

Same network and PPO values as ``himloco_rsl_rl_cfg.py``. Runs log to the same folders
(``logs/himloco_rsl_rl/hexapod_{rough,flat}``) so HIMLoco's ``play.py`` finds the checkpoints.
"""

from himloco_lab.rsl_rl.config import HIMPPPOAlgorithmCfg

from isaaclab.utils import configclass

from .himloco_rsl_rl_cfg import HexapodFlatHIMRunnerCfg, HexapodRoughHIMRunnerCfg


@configclass
class HexapodPPOAlgorithmCfg(HIMPPPOAlgorithmCfg):
    estimator_learning_rate: float | None = None
    """Estimator learning rate. ``None``: follow the adaptive PPO learning rate (HIMLoco's behaviour)."""


_ALGORITHM = HexapodPPOAlgorithmCfg(
    value_loss_coef=1.0,
    use_clipped_value_loss=True,
    clip_param=0.2,
    entropy_coef=0.01,
    num_learning_epochs=5,
    num_mini_batches=4,
    learning_rate=1.0e-3,
    schedule="adaptive",
    gamma=0.99,
    lam=0.95,
    desired_kl=0.01,
    max_grad_norm=1.0,
    estimator_learning_rate=None,
)


@configclass
class HexapodRoughPPORunnerCfg(HexapodRoughHIMRunnerCfg):
    class_name: str = "HexapodPPORunner"
    algorithm_class_name: str = "HexapodPPO"
    algorithm: HexapodPPOAlgorithmCfg = _ALGORITHM


@configclass
class HexapodFlatPPORunnerCfg(HexapodFlatHIMRunnerCfg):
    class_name: str = "HexapodPPORunner"
    algorithm_class_name: str = "HexapodPPO"
    algorithm: HexapodPPOAlgorithmCfg = _ALGORITHM
