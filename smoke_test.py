"""Smoke test: open pygame window, step env for 3 seconds, auto-close."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pygame
import numpy as np
from env.lander_env import LanderEnv
from env.renderer   import GameRenderer
from agent.networks import ActorCritic
import torch

print("Initialising...")
env      = LanderEnv()
renderer = GameRenderer()
net      = ActorCritic()   # untrained — random behaviour

obs, _ = env.reset()
ep_reward = 0.0
step = 0
max_steps = 180   # 3 seconds at 60 fps

print("Opening pygame window — auto-closes after 3 seconds...")

running = True
while running and step < max_steps:
    obs_t  = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        action, _, _ = net.get_action(obs_t)
    action = action.squeeze(0).numpy()

    obs, reward, term, trunc, info = env.step(action)
    ep_reward += reward
    step += 1

    alive = renderer.render(
        state    = env.state,
        terrain  = env.terrain,
        weather  = env.weather,
        action   = action,
        hud_data = {
            "episode":      1,
            "ep_step":      step,
            "reward":       ep_reward,
            "success_rate": 0.0,
            "stage":        0,
            "total_steps":  step,
        },
    )
    if not alive or term or trunc:
        running = False

renderer.close()
env.close()
print(f"Smoke test passed — {step} steps, total reward {ep_reward:.2f}")
