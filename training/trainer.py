"""Training loop with live pygame visualisation (single-env) or fast headless mode."""

import os
import time
import numpy as np

from env.lander_env      import LanderEnv
from env.renderer        import GameRenderer
from agent.ppo_agent     import PPOAgent
from training.curriculum import CurriculumManager
from utils.logger        import TrainingLogger
from utils.config import (
    TOTAL_TIMESTEPS, CHECKPOINT_EVERY, CURRICULUM_CHECK,
    MODEL_DIR, LOG_DIR, SCREEN_W, SCREEN_H,
    VISUAL_RENDER_EVERY,
)


# ── module-level worker so it pickles on Windows spawn-mode multiprocessing ──

def _env_worker(conn, weather_weights, platform_width):
    """Subprocess env worker for fast headless training."""
    env = LanderEnv(
        weather_weights=list(weather_weights),
        platform_width=platform_width,
    )
    obs, _ = env.reset()
    conn.send(obs)
    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "step":
                o, r, term, trunc, info = env.step(data)
                done = term or trunc
                if done:
                    o, _ = env.reset()
                conn.send((o, r, done, info))
            elif cmd == "set_params":
                env.weather_weights = list(data["ww"])
                env.platform_width  = data["pw"]
                o, _ = env.reset()
                conn.send(o)
            elif cmd == "close":
                env.close()
                conn.close()
                break
    except (EOFError, KeyboardInterrupt):
        env.close()
        conn.close()


class Trainer:
    """Orchestrates PPO training with curriculum, logging, and live visuals."""

    def __init__(
        self,
        total_steps:   int  = TOTAL_TIMESTEPS,
        checkpoint_ev: int  = CHECKPOINT_EVERY,
        curriculum_ev: int  = CURRICULUM_CHECK,
        run_name:      str | None = None,
        headless:      bool = False,
        render_every:  int  = VISUAL_RENDER_EVERY,
    ):
        self.total_steps   = total_steps
        self.checkpoint_ev = checkpoint_ev
        self.curriculum_ev = curriculum_ev
        self.headless      = headless
        self.render_every  = max(1, int(render_every))

        self.curriculum = CurriculumManager()
        # n_envs=1 for visual training. _fast_train rebuilds the agent at N_ENVS.
        self.agent = PPOAgent(n_envs=1)
        self.logger = TrainingLogger(log_dir=LOG_DIR, run_name=run_name)

        os.makedirs(MODEL_DIR, exist_ok=True)

    # ── public entry ──────────────────────────────────────────────────────────

    def train(self) -> None:
        if self.headless:
            self._fast_train()
        else:
            self._visual_train()

    # ── visual training (single env in main process + pygame) ────────────────

    def _visual_train(self) -> None:
        print(f"[Trainer] Visual training - {self.total_steps:,} steps")
        print(f"[Trainer] Curriculum start: {self.curriculum.stage.name}")

        env      = self._make_env()
        renderer = GameRenderer(SCREEN_W, SCREEN_H)

        obs, _ = env.reset()
        ep_reward   = 0.0
        ep_step     = 0
        episode     = 0
        global_step = 0
        last_losses: dict = {}
        start_time  = time.time()

        try:
            while global_step < self.total_steps:
                # ── collect one transition ─────────────────────────────────
                actions, log_probs, values = self.agent.get_actions(obs[np.newaxis])
                action = actions[0]

                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                # IMPORTANT: store into the agent's OWN buffer (not a separate one)
                self.agent.store(
                    obs[np.newaxis],
                    actions,
                    np.array([reward], dtype=np.float32),
                    values,
                    log_probs,
                    np.array([float(done)], dtype=np.float32),
                )

                ep_reward   += reward
                ep_step     += 1
                global_step += 1

                # ── render (every Nth step to allow speed-ups) ─────────────
                if global_step % self.render_every == 0:
                    alive = renderer.render(
                        state    = env.state,
                        terrain  = env.terrain,
                        weather  = env.weather,
                        action   = action,
                        hud_data = {
                            "episode":      episode,
                            "ep_step":      ep_step,
                            "reward":       ep_reward,
                            "success_rate": self.curriculum.recent_success_rate(),
                            "stage":        self.curriculum.stage_index,
                            "total_steps":  global_step,
                            "losses":       last_losses or None,
                        },
                    )
                    if not alive:
                        print("\n[Trainer] Window closed by user.")
                        break

                # ── episode end ────────────────────────────────────────────
                if done:
                    episode += 1
                    success = bool(info.get("success", False))
                    self.curriculum.record(success)

                    self.logger.log_episode(
                        episode          = episode,
                        total_steps      = global_step,
                        episode_reward   = ep_reward,
                        episode_length   = ep_step,
                        success          = success,
                        weather_mode     = int(info.get("weather_mode", 0)),
                        curriculum_stage = self.curriculum.stage_index,
                        policy_loss      = last_losses.get("policy_loss",  0.0),
                        value_loss       = last_losses.get("value_loss",   0.0),
                        entropy_loss     = last_losses.get("entropy_loss", 0.0),
                    )

                    if episode % self.curriculum_ev == 0:
                        if self.curriculum.maybe_advance():
                            env.weather_weights = list(self.curriculum.weather_weights)
                            env.platform_width  = self.curriculum.platform_width

                    if episode % self.checkpoint_ev == 0:
                        path = os.path.join(MODEL_DIR,
                                            f"checkpoint_ep{episode:05d}.pt")
                        self.agent.save(path)

                    sps  = global_step / max(time.time() - start_time, 1)
                    rate = self.curriculum.recent_success_rate()
                    print(
                        f"\rEp {episode:5d}  step {global_step:8,}  "
                        f"rew {ep_reward:+8.1f}  {'OK' if success else 'XX'}  "
                        f"rate {rate:.2f}  stg {self.curriculum.stage_index}  "
                        f"{sps:.0f} sps   ",
                        end="", flush=True,
                    )

                    obs, _ = env.reset()
                    ep_reward = 0.0
                    ep_step   = 0
                else:
                    obs = next_obs

                # ── PPO update when buffer full ────────────────────────────
                if self.agent.buffer.is_full:
                    last_dones  = np.array([float(done)], dtype=np.float32)
                    last_losses = self.agent.update(obs[np.newaxis], last_dones)

        except KeyboardInterrupt:
            print("\n[Trainer] Interrupted.")
        finally:
            path = os.path.join(MODEL_DIR, "final.pt")
            self.agent.save(path)
            print(f"\n[Trainer] Saved -> {path}")
            env.close()
            renderer.close()
            self.logger.close()

    # ── headless fast training (multi-env subprocess) ────────────────────────

    def _fast_train(self) -> None:
        """Headless N_ENVS parallel training — no pygame, maximum throughput."""
        from multiprocessing import Process, Pipe

        N_ENVS = 4

        # rebuild agent at correct env count
        self.agent = PPOAgent(n_envs=N_ENVS)

        ww = list(self.curriculum.weather_weights)
        pw = self.curriculum.platform_width
        conns, procs = [], []
        for _ in range(N_ENVS):
            pc, cc = Pipe()
            p = Process(target=_env_worker, args=(cc, ww, pw), daemon=True)
            p.start()
            conns.append(pc); procs.append(p)

        obs   = np.stack([c.recv() for c in conns])
        ep_rewards = [0.0] * N_ENVS
        ep_steps   = [0]   * N_ENVS
        episode = 0; global_step = 0; last_losses: dict = {}
        start_time = time.time()

        print(f"[Trainer] Fast headless training - "
              f"{N_ENVS} envs, {self.total_steps:,} steps")

        try:
            while global_step < self.total_steps:
                actions, log_probs, values = self.agent.get_actions(obs)
                for c, a in zip(conns, actions):
                    c.send(("step", a))
                results = [c.recv() for c in conns]
                next_obs_list, rews, dones_list, infos = zip(*results)

                next_obs = np.stack(next_obs_list)
                rews     = np.array(rews, dtype=np.float32)
                dones_f  = np.array(dones_list, dtype=np.float32)

                self.agent.store(obs, actions, rews, values, log_probs, dones_f)
                obs = next_obs
                global_step += N_ENVS

                for i in range(N_ENVS):
                    ep_rewards[i] += rews[i]
                    ep_steps[i]   += 1
                    if dones_list[i]:
                        episode += 1
                        success = bool(infos[i].get("success", False))
                        self.curriculum.record(success)
                        self.logger.log_episode(
                            episode          = episode,
                            total_steps      = global_step,
                            episode_reward   = ep_rewards[i],
                            episode_length   = ep_steps[i],
                            success          = success,
                            weather_mode     = int(infos[i].get("weather_mode", 0)),
                            curriculum_stage = self.curriculum.stage_index,
                            policy_loss      = last_losses.get("policy_loss",  0.0),
                            value_loss       = last_losses.get("value_loss",   0.0),
                            entropy_loss     = last_losses.get("entropy_loss", 0.0),
                        )
                        if episode % self.curriculum_ev == 0:
                            if self.curriculum.maybe_advance():
                                for c in conns:
                                    c.send(("set_params", {
                                        "ww": self.curriculum.weather_weights,
                                        "pw": self.curriculum.platform_width,
                                    }))
                                    c.recv()
                        if episode % self.checkpoint_ev == 0:
                            self.agent.save(os.path.join(
                                MODEL_DIR, f"checkpoint_ep{episode:05d}.pt"))
                        sps = global_step / max(time.time() - start_time, 1)
                        print(
                            f"\rEp {episode:5d}  step {global_step:8,}  "
                            f"rew {ep_rewards[i]:+8.1f}  "
                            f"{'OK' if success else 'XX'}  "
                            f"rate {self.curriculum.recent_success_rate():.2f}  "
                            f"stg {self.curriculum.stage_index}  {sps:.0f} sps   ",
                            end="", flush=True)
                        ep_rewards[i] = 0.0; ep_steps[i] = 0

                if self.agent.buffer.is_full:
                    last_losses = self.agent.update(obs, dones_f)

        except KeyboardInterrupt:
            print("\n[Trainer] Interrupted.")
        finally:
            self.agent.save(os.path.join(MODEL_DIR, "final.pt"))
            for c in conns:
                try:
                    c.send(("close", None))
                except Exception:
                    pass
            for p in procs:
                p.join(timeout=2)
            self.logger.close()

    # ── helper ───────────────────────────────────────────────────────────────

    def _make_env(self) -> LanderEnv:
        return LanderEnv(
            weather_weights = list(self.curriculum.weather_weights),
            platform_width  = self.curriculum.platform_width,
        )
