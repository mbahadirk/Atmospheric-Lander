"""Curriculum learning: auto-advance through 4 difficulty stages."""

from dataclasses import dataclass, field


@dataclass
class Stage:
    name:            str
    weather_weights: list[float]
    platform_width:  int
    pass_rate:       float      # success rate threshold to advance
    window:          int = 50   # episodes to evaluate over


STAGES: list[Stage] = [
    Stage(
        name            = "Stage 0 — Basic Landing (CALM)",
        weather_weights = [1.0, 0.0, 0.0, 0.0],
        platform_width  = 200,
        pass_rate       = 0.70,
    ),
    Stage(
        name            = "Stage 1 — Windy Landing",
        weather_weights = [0.3, 0.7, 0.0, 0.0],
        platform_width  = 120,
        pass_rate       = 0.60,
    ),
    Stage(
        name            = "Stage 2 — Stormy Landing",
        weather_weights = [0.1, 0.3, 0.6, 0.0],
        platform_width  = 80,
        pass_rate       = 0.50,
    ),
    Stage(
        name            = "Stage 3 — Hurricane Mode",
        weather_weights = [0.0, 0.2, 0.3, 0.5],
        platform_width  = 60,
        pass_rate       = 0.0,    # final stage — no auto-advance
    ),
]


class CurriculumManager:
    """Tracks episode outcomes and advances difficulty when ready."""

    def __init__(self):
        self._stage_idx = 0
        self._history:  list[int] = []   # 1 = success, 0 = failure

    @property
    def stage(self) -> Stage:
        return STAGES[self._stage_idx]

    @property
    def stage_index(self) -> int:
        return self._stage_idx

    def record(self, success: bool) -> None:
        """Record one episode outcome."""
        self._history.append(int(success))

    def maybe_advance(self) -> bool:
        """Check if we should advance to the next stage. Returns True if advanced."""
        stage = self.stage
        if self._stage_idx >= len(STAGES) - 1:
            return False        # already at final stage

        window = self._history[-stage.window:]
        if len(window) < stage.window:
            return False

        rate = sum(window) / len(window)
        if rate >= stage.pass_rate:
            self._stage_idx += 1
            self._history.clear()   # fresh history for new stage
            print(f"\n[Curriculum] Advanced -> {STAGES[self._stage_idx].name}")
            return True
        return False

    def recent_success_rate(self) -> float:
        window = self.stage.window
        recent = self._history[-window:]
        if not recent:
            return 0.0
        return sum(recent) / len(recent)

    @property
    def weather_weights(self) -> list[float]:
        return self.stage.weather_weights

    @property
    def platform_width(self) -> int:
        return self.stage.platform_width
