"""Entry point.  python main.py --mode [train|train-fast|eval|render|demo]"""

import sys
import os
import argparse
import numpy as np

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _args():
    p = argparse.ArgumentParser(description="Atmospheric Lander RL")
    p.add_argument("--mode", default="train",
                   choices=["train", "train-fast", "eval", "render", "demo"],
                   help=(
                       "train       : visual training with live pygame window\n"
                       "train-fast  : headless 4-env training (max speed)\n"
                       "eval        : run saved model, text output\n"
                       "render      : run saved model with full visuals\n"
                       "demo        : best agent vs hurricane mode"
                   ))
    p.add_argument("--model",    default=None,  help="Path to .pt checkpoint")
    p.add_argument("--steps",    type=int, default=None, help="Override total timesteps")
    p.add_argument("--episodes", type=int, default=10,   help="Episodes for eval/render")
    p.add_argument("--stage",    type=int, default=0,
                   help="Curriculum stage for render/demo (0-3)")
    return p.parse_args()


# ── eval / render / demo ──────────────────────────────────────────────────────

def run_play(args, visual: bool = True):
    import pygame
    from env.lander_env      import LanderEnv
    from env.renderer        import GameRenderer
    from agent.ppo_agent     import PPOAgent
    from training.curriculum import STAGES
    import utils.config as cfg

    stage     = STAGES[min(args.stage, 3)]
    env       = LanderEnv(weather_weights=stage.weather_weights,
                          platform_width=stage.platform_width)
    agent     = PPOAgent(n_envs=1)

    model_path = args.model or os.path.join(cfg.MODEL_DIR, "final.pt")
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        print("  Run  python main.py --mode train  first.")
        sys.exit(1)
    agent.load(model_path)

    renderer = GameRenderer(cfg.SCREEN_W, cfg.SCREEN_H) if visual else None
    wins = 0

    for ep in range(args.episodes):
        obs, _ = env.reset()
        done = False; total_reward = 0.0; step_n = 0

        while not done:
            actions, _, _ = agent.get_actions(obs[np.newaxis])
            action = actions[0]
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step_n += 1
            done = terminated or truncated

            if visual and renderer:
                alive = renderer.render(
                    state    = env.state,
                    terrain  = env.terrain,
                    weather  = env.weather,
                    action   = action,
                    hud_data = {
                        "episode":      ep + 1,
                        "ep_step":      step_n,
                        "reward":       total_reward,
                        "success_rate": wins / max(ep, 1),
                        "stage":        args.stage,
                        "total_steps":  (ep + 1) * step_n,
                    },
                )
                if not alive:
                    break

        if info.get("success"):
            wins += 1
        status = "SUCCESS ✓" if info.get("success") else \
                 "CRASH   ✗" if info.get("crashed") else "FAILED"
        print(f"Ep {ep+1:3d}  {status}  reward {total_reward:+8.1f}  steps {step_n}")

    print(f"\n{'='*45}")
    print(f"Result: {wins}/{args.episodes} landings "
          f"({wins / args.episodes * 100:.1f}%)")
    env.close()
    if renderer:
        renderer.close()


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    args = _args()

    if args.mode == "train":
        from training.trainer import Trainer
        import utils.config as cfg
        if args.steps:
            cfg.TOTAL_TIMESTEPS = args.steps
        Trainer(total_steps=cfg.TOTAL_TIMESTEPS, headless=False).train()

    elif args.mode == "train-fast":
        from training.trainer import Trainer
        import utils.config as cfg
        if args.steps:
            cfg.TOTAL_TIMESTEPS = args.steps
        Trainer(total_steps=cfg.TOTAL_TIMESTEPS, headless=True).train()

    elif args.mode == "eval":
        run_play(args, visual=False)

    elif args.mode == "render":
        run_play(args, visual=True)

    elif args.mode == "demo":
        args.stage = 3
        run_play(args, visual=True)


if __name__ == "__main__":
    main()
