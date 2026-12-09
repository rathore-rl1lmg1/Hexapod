# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""TorchScript export of a hexapod policy (estimator + actor in one file).

HIMLoco's ``export_himloco_policy_as_jit`` takes the first 45 values of the history as the current step
(the Go2's step size). A hexapod step has 63 values (``num_one_step_obs``), so its file would fail on the
first call; this exporter reads the size from the network. The ONNX export (``export_himloco_policy_as_onnx``)
has no fixed sizes and is used as is.
"""

from __future__ import annotations

import copy
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class _HexapodPolicy(nn.Module):
    def __init__(self, actor_critic):
        super().__init__()
        self.estimator = copy.deepcopy(actor_critic.estimator.encoder)
        self.actor = copy.deepcopy(actor_critic.actor)
        self.num_one_step_obs: int = actor_critic.num_one_step_obs

    def forward(self, obs_history: torch.Tensor) -> torch.Tensor:
        """obs_history: (batch, history steps x num_one_step_obs), newest step first -> actions."""
        parts = self.estimator(obs_history)
        vel = parts[..., :3]
        z = F.normalize(parts[..., 3:], dim=-1, p=2.0)
        return self.actor(torch.cat((obs_history[..., : self.num_one_step_obs], vel, z), dim=-1))


def export_policy_as_jit(actor_critic, path: str, filename: str = "policy.pt") -> str:
    """Save ``actor_critic``'s inference policy (as ``act_inference``) as TorchScript; returns the file path."""
    os.makedirs(path, exist_ok=True)
    module = _HexapodPolicy(actor_critic).to("cpu").eval()
    file = os.path.join(path, filename)
    torch.jit.script(module).save(file)
    return file
