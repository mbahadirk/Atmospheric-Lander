"""PPO (Proximal Policy Optimization) agent implementation from scratch."""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agent.networks      import ActorCritic
from agent.replay_buffer import RolloutBuffer
from utils.config import (
    LEARNING_RATE, PPO_EPSILON, VALUE_COEF, ENTROPY_COEF,
    MAX_GRAD_NORM, N_STEPS, BATCH_SIZE, N_EPOCHS,
    N_ENVS, OBS_DIM, ACT_DIM, GAMMA, GAE_LAMBDA,
)


class PPOAgent:
    """Clipped PPO with GAE, Huber value loss, and entropy bonus."""

    def __init__(
        self,
        obs_dim:       int   = OBS_DIM,
        act_dim:       int   = ACT_DIM,
        n_envs:        int   = N_ENVS,
        n_steps:       int   = N_STEPS,
        batch_size:    int   = BATCH_SIZE,
        n_epochs:      int   = N_EPOCHS,
        lr:            float = LEARNING_RATE,
        gamma:         float = GAMMA,
        gae_lambda:    float = GAE_LAMBDA,
        ppo_epsilon:   float = PPO_EPSILON,
        value_coef:    float = VALUE_COEF,
        entropy_coef:  float = ENTROPY_COEF,
        max_grad_norm: float = MAX_GRAD_NORM,
        device:        str   = "auto",
    ):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.n_envs       = n_envs
        self.n_steps      = n_steps
        self.batch_size   = batch_size
        self.n_epochs     = n_epochs
        self.ppo_epsilon  = ppo_epsilon
        self.value_coef   = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm

        self.network = ActorCritic(obs_dim, act_dim).to(device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr, eps=1e-5)
        self.huber = nn.HuberLoss()

        self.buffer = RolloutBuffer(
            n_steps=n_steps,
            n_envs=n_envs,
            obs_dim=obs_dim,
            act_dim=act_dim,
            gamma=gamma,
            gae_lam=gae_lambda,
            device=device,
        )

        self.total_steps    = 0
        self._last_policy_loss  = 0.0
        self._last_value_loss   = 0.0
        self._last_entropy_loss = 0.0

    # ── action sampling ───────────────────────────────────────────────────────

    @torch.no_grad()
    def get_actions(
        self, obs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Given (n_envs, obs_dim) numpy array, return actions, log_probs, values."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        actions, log_probs, values = self.network.get_action(obs_t)
        return (
            actions.cpu().numpy(),
            log_probs.cpu().numpy(),
            values.cpu().numpy(),
        )

    # ── buffer management ─────────────────────────────────────────────────────

    def store(
        self,
        obs:      np.ndarray,
        action:   np.ndarray,
        reward:   np.ndarray,
        value:    np.ndarray,
        log_prob: np.ndarray,
        done:     np.ndarray,
    ) -> None:
        self.buffer.add(obs, action, reward, value, log_prob, done)
        self.total_steps += self.n_envs

    # ── PPO update ────────────────────────────────────────────────────────────

    def update(self, last_obs: np.ndarray, last_dones: np.ndarray) -> dict:
        """Compute GAE and run N_EPOCHS of PPO mini-batch updates."""
        # bootstrap value for last observation
        with torch.no_grad():
            last_obs_t = torch.as_tensor(last_obs, dtype=torch.float32,
                                         device=self.device)
            _, _, last_values = self.network.forward(last_obs_t)
            last_values = last_values.cpu().numpy()

        self.buffer.compute_gae(last_values, last_dones.astype(np.float32))

        policy_losses  = []
        value_losses   = []
        entropy_losses = []

        for _ in range(self.n_epochs):
            for obs_b, act_b, old_lp_b, adv_b, ret_b in self.buffer.get_batches(
                self.batch_size
            ):
                log_prob, value, entropy = self.network.evaluate(obs_b, act_b)

                ratio       = torch.exp(log_prob - old_lp_b)
                surr1       = ratio * adv_b
                surr2       = torch.clamp(ratio, 1 - self.ppo_epsilon,
                                          1 + self.ppo_epsilon) * adv_b
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss  = self.huber(value, ret_b)
                entropy_loss = -entropy.mean()

                loss = (
                    policy_loss
                    + self.value_coef  * value_loss
                    + self.entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(),
                                         self.max_grad_norm)
                self.optimizer.step()

                policy_losses.append(policy_loss.item())
                value_losses.append(value_loss.item())
                entropy_losses.append(entropy_loss.item())

        self.buffer.reset()

        self._last_policy_loss  = float(np.mean(policy_losses))
        self._last_value_loss   = float(np.mean(value_losses))
        self._last_entropy_loss = float(np.mean(entropy_losses))

        return {
            "policy_loss":  self._last_policy_loss,
            "value_loss":   self._last_value_loss,
            "entropy_loss": self._last_entropy_loss,
        }

    # ── persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "network":    self.network.state_dict(),
            "optimizer":  self.optimizer.state_dict(),
            "total_steps": self.total_steps,
        }, path)

    def load(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint["network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.total_steps = checkpoint.get("total_steps", 0)
        print(f"[PPO] Loaded checkpoint from {path} "
              f"(step {self.total_steps:,})")

    @property
    def last_losses(self) -> tuple[float, float, float]:
        return self._last_policy_loss, self._last_value_loss, self._last_entropy_loss
