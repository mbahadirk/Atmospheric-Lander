"""Rollout buffer for on-policy PPO with GAE computation."""

import numpy as np
import torch
from utils.config import GAMMA, GAE_LAMBDA, N_STEPS, N_ENVS, OBS_DIM, ACT_DIM


class RolloutBuffer:
    """Stores N_STEPS × N_ENVS transitions and computes GAE advantages."""

    def __init__(
        self,
        n_steps: int  = N_STEPS,
        n_envs:  int  = N_ENVS,
        obs_dim: int  = OBS_DIM,
        act_dim: int  = ACT_DIM,
        gamma:   float = GAMMA,
        gae_lam: float = GAE_LAMBDA,
        device:  str  = "cpu",
    ):
        self.n_steps = n_steps
        self.n_envs  = n_envs
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.gamma   = gamma
        self.gae_lam = gae_lam
        self.device  = device

        self.observations = np.zeros((n_steps, n_envs, obs_dim), dtype=np.float32)
        self.actions      = np.zeros((n_steps, n_envs, act_dim), dtype=np.float32)
        self.rewards      = np.zeros((n_steps, n_envs),          dtype=np.float32)
        self.values       = np.zeros((n_steps, n_envs),          dtype=np.float32)
        self.log_probs    = np.zeros((n_steps, n_envs),          dtype=np.float32)
        self.dones        = np.zeros((n_steps, n_envs),          dtype=np.float32)
        self.advantages   = np.zeros((n_steps, n_envs),          dtype=np.float32)
        self.returns      = np.zeros((n_steps, n_envs),          dtype=np.float32)

        self._ptr = 0
        self._full = False

    def reset(self) -> None:
        self._ptr  = 0
        self._full = False

    def add(
        self,
        obs:      np.ndarray,
        action:   np.ndarray,
        reward:   np.ndarray,
        value:    np.ndarray,
        log_prob: np.ndarray,
        done:     np.ndarray,
    ) -> None:
        self.observations[self._ptr] = obs
        self.actions[self._ptr]      = action
        self.rewards[self._ptr]      = reward
        self.values[self._ptr]       = value
        self.log_probs[self._ptr]    = log_prob
        self.dones[self._ptr]        = done
        self._ptr += 1
        if self._ptr >= self.n_steps:
            self._full = True

    def compute_gae(self, last_values: np.ndarray, last_dones: np.ndarray) -> None:
        """Compute GAE advantages and discounted returns in-place."""
        gae = np.zeros(self.n_envs, dtype=np.float32)

        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                next_non_terminal = 1.0 - last_dones
                next_value        = last_values
            else:
                next_non_terminal = 1.0 - self.dones[t + 1]
                next_value        = self.values[t + 1]

            delta = (
                self.rewards[t]
                + self.gamma * next_value * next_non_terminal
                - self.values[t]
            )
            gae = delta + self.gamma * self.gae_lam * next_non_terminal * gae
            self.advantages[t] = gae

        self.returns = self.advantages + self.values

    def get_batches(self, batch_size: int):
        """Yield random mini-batches of (obs, act, log_prob, adv, ret)."""
        total = self.n_steps * self.n_envs

        # flatten (steps, envs, ...) → (total, ...)
        obs      = self.observations.reshape(total, self.obs_dim)
        actions  = self.actions.reshape(total, self.act_dim)
        log_prbs = self.log_probs.reshape(total)
        advs     = self.advantages.reshape(total)
        rets     = self.returns.reshape(total)

        # normalise advantages
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        indices = np.random.permutation(total)
        start   = 0
        while start < total:
            batch_idx = indices[start : start + batch_size]
            start += batch_size
            yield (
                torch.as_tensor(obs[batch_idx],      device=self.device),
                torch.as_tensor(actions[batch_idx],  device=self.device),
                torch.as_tensor(log_prbs[batch_idx], device=self.device),
                torch.as_tensor(advs[batch_idx],     device=self.device),
                torch.as_tensor(rets[batch_idx],     device=self.device),
            )

    @property
    def is_full(self) -> bool:
        return self._full
