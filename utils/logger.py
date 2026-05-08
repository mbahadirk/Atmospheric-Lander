"""CSV-based training metrics logger."""

import csv
import os
import time
from pathlib import Path


class TrainingLogger:
    FIELDS = [
        "timestamp", "episode", "total_steps",
        "episode_reward", "episode_length", "success",
        "success_rate_100", "weather_mode", "curriculum_stage",
        "policy_loss", "value_loss", "entropy_loss",
    ]

    def __init__(self, log_dir: str = "logs", run_name: str | None = None):
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        if run_name is None:
            run_name = f"run_{int(time.time())}"
        self.csv_path = os.path.join(log_dir, f"{run_name}.csv")
        self._file = open(self.csv_path, "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDS)
        self._writer.writeheader()
        self._file.flush()

        self._episode_rewards: list[float] = []
        self._episode_success: list[int] = []

    def log_episode(
        self,
        episode: int,
        total_steps: int,
        episode_reward: float,
        episode_length: int,
        success: bool,
        weather_mode: int,
        curriculum_stage: int,
        policy_loss: float = 0.0,
        value_loss: float = 0.0,
        entropy_loss: float = 0.0,
    ) -> None:
        self._episode_rewards.append(episode_reward)
        self._episode_success.append(int(success))
        window = self._episode_success[-100:]
        success_rate = sum(window) / len(window)

        row = {
            "timestamp": round(time.time(), 2),
            "episode": episode,
            "total_steps": total_steps,
            "episode_reward": round(episode_reward, 3),
            "episode_length": episode_length,
            "success": int(success),
            "success_rate_100": round(success_rate, 4),
            "weather_mode": weather_mode,
            "curriculum_stage": curriculum_stage,
            "policy_loss": round(policy_loss, 6),
            "value_loss": round(value_loss, 6),
            "entropy_loss": round(entropy_loss, 6),
        }
        self._writer.writerow(row)
        self._file.flush()

    def recent_success_rate(self, window: int = 50) -> float:
        if not self._episode_success:
            return 0.0
        w = self._episode_success[-window:]
        return sum(w) / len(w)

    def close(self) -> None:
        self._file.close()

    def __del__(self):
        try:
            self._file.close()
        except Exception:
            pass
