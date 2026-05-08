"""Actor-Critic neural network (shared backbone, separate heads)."""

import math
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
from utils.config import (
    OBS_DIM, ACT_DIM, HIDDEN_SIZE, HEAD_SIZE,
    LOG_STD_INIT, LOG_STD_MIN, LOG_STD_MAX,
)


def orthogonal_init(module: nn.Module, gain: float = math.sqrt(2)) -> nn.Module:
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=gain)
            nn.init.zeros_(m.bias)
    return module


class ActorCritic(nn.Module):
    """Shared-backbone actor-critic for PPO.

    Forward returns (action_mean, log_std, value).
    """

    def __init__(
        self,
        obs_dim: int  = OBS_DIM,
        act_dim: int  = ACT_DIM,
        hidden: int   = HIDDEN_SIZE,
        head: int     = HEAD_SIZE,
    ):
        super().__init__()

        # shared feature extractor
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden),  nn.Tanh(),
        )

        # actor head — outputs mean of Gaussian policy
        self.actor_head = nn.Sequential(
            nn.Linear(hidden, head), nn.Tanh(),
            nn.Linear(head, act_dim),
        )

        # learnable log_std (one per action dimension)
        self.log_std = nn.Parameter(
            torch.full((act_dim,), LOG_STD_INIT)
        )

        # critic head — outputs scalar V(s)
        self.critic_head = nn.Sequential(
            nn.Linear(hidden, head), nn.Tanh(),
            nn.Linear(head, 1),
        )

        # initialise weights
        orthogonal_init(self.shared)
        orthogonal_init(self.actor_head, gain=0.01)   # small init for smooth start
        orthogonal_init(self.critic_head)

    def forward(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat    = self.shared(obs)
        mean    = self.actor_head(feat)
        log_std = self.log_std.expand_as(mean)
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        value   = self.critic_head(feat).squeeze(-1)
        return mean, log_std, value

    def get_action(
        self, obs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample action, return (action_clipped, log_prob, value)."""
        mean, log_std, value = self.forward(obs)
        dist   = Normal(mean, log_std.exp())
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)

        # clip to valid action ranges
        # action[0] in [0,1], action[1,2] in [-1,1]
        action_clipped = torch.stack([
            action[..., 0].clamp(0, 1),
            action[..., 1].clamp(-1, 1),
            action[..., 2].clamp(-1, 1),
        ], dim=-1)

        return action_clipped, log_prob, value

    def evaluate(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate existing actions; return (log_prob, value, entropy)."""
        mean, log_std, value = self.forward(obs)
        dist     = Normal(mean, log_std.exp())
        log_prob = dist.log_prob(action).sum(-1)
        entropy  = dist.entropy().sum(-1)
        return log_prob, value, entropy
