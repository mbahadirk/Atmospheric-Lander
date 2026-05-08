"""Weather system: CALM / WINDY / STORMY / HURRICANE modes."""

import math
import random
import numpy as np
from utils.config import (
    WIND_FORCE_COEF, WIND_TORQUE_COEF,
    WIND_X_MAX, WIND_Y_MAX,
)


class WeatherMode:
    CALM      = 0
    WINDY     = 1
    STORMY    = 2
    HURRICANE = 3

    NAMES = {0: "CALM", 1: "WINDY", 2: "STORMY", 3: "HURRICANE"}


class WeatherSystem:
    """Atmospheric conditions that exert force + torque on the lander."""

    def __init__(self, mode: int = WeatherMode.CALM, seed: int | None = None):
        self._rng    = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)
        self.mode    = mode
        self._step   = 0
        self._t      = 0.0

        self._wind_base_x = 0.0
        self._wind_base_y = 0.0

        self.wind_x     = 0.0
        self.wind_y     = 0.0
        self.turbulence = 0.0

        self._init_mode()

    # ── mode setup ────────────────────────────────────────────────────────────

    def _init_mode(self) -> None:
        self._step = 0
        self._t = 0.0
        self.wind_x = 0.0
        self.wind_y = 0.0
        self.turbulence = 0.0

        if self.mode == WeatherMode.CALM:
            return

        if self.mode == WeatherMode.WINDY:
            self._wind_base_x = self._rng.uniform(-8, 8)
            self._wind_base_y = self._rng.uniform(-2, 2)
            self.turbulence   = self._rng.uniform(0.10, 0.25)

        elif self.mode == WeatherMode.STORMY:
            self._wind_base_x = self._rng.uniform(-12, 12)
            self._wind_base_y = self._rng.uniform(-3, 3)
            self.turbulence   = self._rng.uniform(0.35, 0.6)

        elif self.mode == WeatherMode.HURRICANE:
            self._wind_base_x = self._rng.uniform(-14, 14)
            self._wind_base_y = self._rng.uniform(-4, 4)
            self.turbulence   = self._rng.uniform(0.7, 1.0)

        self.wind_x = self._wind_base_x
        self.wind_y = self._wind_base_y

    def reset(self, mode: int | None = None) -> None:
        if mode is not None:
            self.mode = mode
        self._init_mode()

    # ── per-step update ───────────────────────────────────────────────────────

    @staticmethod
    def _perlin(t: float, freq: float = 0.02, amp: float = 1.0) -> float:
        """Cheap pseudo-Perlin via summed sines."""
        return amp * (
            0.6 * math.sin(freq * t)
            + 0.3 * math.sin(freq * 2.7 * t + 1.3)
            + 0.1 * math.sin(freq * 7.1 * t + 2.9)
        )

    def step(self) -> tuple[float, float, float, float]:
        """Advance one tick. Returns (wind_x, wind_y, turb, torque)."""
        self._step += 1
        self._t    += 1.0

        if self.mode == WeatherMode.CALM:
            torque = 0.0

        elif self.mode == WeatherMode.WINDY:
            self.wind_x = self._wind_base_x + self._perlin(self._t,        amp=2.5)
            self.wind_y = self._wind_base_y + self._perlin(self._t + 100,  amp=0.8)
            torque = self.turbulence * float(self._np_rng.normal(0, 1.0))

        elif self.mode == WeatherMode.STORMY:
            self.wind_x = self._wind_base_x \
                          + 4.0 * math.sin(self._t / 35) \
                          + float(self._np_rng.normal(0, 2.0))
            self.wind_y = self._wind_base_y \
                          + 1.5 * math.cos(self._t / 28) \
                          + float(self._np_rng.normal(0, 0.8))
            torque = self.turbulence * float(self._np_rng.normal(0, 1.5))

        elif self.mode == WeatherMode.HURRICANE:
            angle  = self._t * 0.12
            radius = 10.0 + 4.0 * math.sin(self._t * 0.03)
            self.wind_x = self._wind_base_x + radius * math.cos(angle) \
                          + float(self._np_rng.normal(0, 2.5))
            self.wind_y = self._wind_base_y + radius * math.sin(angle) * 0.5 \
                          + float(self._np_rng.normal(0, 1.2))
            # spike gust every ~40 steps
            if self._step % 40 == 0:
                self.wind_x += self._rng.uniform(-8, 8)
                self.wind_y += self._rng.uniform(-4, 4)
            torque = self.turbulence * float(self._np_rng.normal(0, 2.5))
        else:
            torque = 0.0

        # clip to sane ranges
        self.wind_x = float(np.clip(self.wind_x, -WIND_X_MAX, WIND_X_MAX))
        self.wind_y = float(np.clip(self.wind_y, -WIND_Y_MAX, WIND_Y_MAX))

        return self.wind_x, self.wind_y, self.turbulence, torque

    def compute_force(self, wind_x: float, wind_y: float) -> tuple[float, float]:
        """Convert wind (m/s) to a force (N) the lander actually feels."""
        return wind_x * WIND_FORCE_COEF, wind_y * WIND_FORCE_COEF

    def compute_torque(self, raw_torque: float) -> float:
        """Scale per-step random torque term to a meaningful Nm value."""
        return raw_torque * WIND_TORQUE_COEF

    @property
    def mode_name(self) -> str:
        return WeatherMode.NAMES.get(self.mode, "UNKNOWN")
