"""Procedural terrain and landing platform generator."""

import random
import math
import numpy as np
from utils.config import (
    WORLD_WIDTH, WORLD_HEIGHT,
    HUD_LEFT_W, HUD_RIGHT_W, HUD_BOTTOM_H,
)


class Terrain:
    """Lumpy ground with a flat raised landing platform."""

    GROUND_Y_FRAC = 0.84        # ground roughly at 84 % of visible height
    PLATFORM_H    = 14
    NPOINTS       = 60          # terrain polyline resolution

    def __init__(self, platform_width: int = 120, seed: int | None = None):
        self._rng = random.Random(seed)
        self.platform_width = platform_width

        # ground line is above the bottom HUD so it stays visible
        visible_h = WORLD_HEIGHT - HUD_BOTTOM_H
        self.ground_y   = int(visible_h * self.GROUND_Y_FRAC)
        # platform centred between the side HUD panels
        self.platform_x = (HUD_LEFT_W + (WORLD_WIDTH - HUD_RIGHT_W)) // 2
        self.platform_y = self.ground_y - self.PLATFORM_H

        self.poly_points: list[tuple[float, float]] = []
        self._generate()

    # ── generation ────────────────────────────────────────────────────────────

    def _generate(self) -> None:
        self.poly_points = []
        step = WORLD_WIDTH / self.NPOINTS
        half = self.platform_width / 2
        px1 = self.platform_x - half
        px2 = self.platform_x + half

        # one set of phase offsets per generation (so terrain shape is stable)
        ph0 = self._rng.uniform(0, 6)
        ph1 = self._rng.uniform(0, 6)

        for i in range(self.NPOINTS + 1):
            world_x = i * step
            if px1 <= world_x <= px2:
                world_y = self.platform_y
            else:
                # smooth bumpy hills — distance falloff near platform edges
                bump = (
                    14 * math.sin(world_x * 0.018 + ph0)
                    +  7 * math.sin(world_x * 0.045 + ph1)
                    +  3 * math.sin(world_x * 0.11  + ph0 * 1.7)
                )
                # taper toward platform so we don't get a cliff right next to it
                edge_dist = min(abs(world_x - px1), abs(world_x - px2))
                taper = min(1.0, edge_dist / 70.0)
                world_y = self.ground_y + bump * taper
            self.poly_points.append((world_x, world_y))

        # close polygon at the bottom of the world
        self.poly_points.append((WORLD_WIDTH, WORLD_HEIGHT))
        self.poly_points.append((0, WORLD_HEIGHT))

    def reset(self, platform_width: int | None = None,
              seed: int | None = None) -> None:
        if platform_width is not None:
            self.platform_width = platform_width
        if seed is not None:
            self._rng = random.Random(seed)
        self._generate()

    # ── queries ───────────────────────────────────────────────────────────────

    @property
    def platform_rect(self) -> tuple[float, float, float, float]:
        """(x1, y1, x2, y2) bounding box of the landing platform top surface."""
        half = self.platform_width / 2
        return (
            self.platform_x - half,
            self.platform_y - self.PLATFORM_H,
            self.platform_x + half,
            self.platform_y,
        )

    def height_at(self, x: float) -> float:
        """Ground height (world Y) at given X via linear interpolation."""
        pts = self.poly_points[:-2]
        if not pts:
            return self.ground_y
        x = float(np.clip(x, 0, WORLD_WIDTH))
        step = WORLD_WIDTH / self.NPOINTS
        idx = min(int(x / step), len(pts) - 2)
        x0, y0 = pts[idx]
        x1, y1 = pts[idx + 1]
        if x1 == x0:
            return y0
        t = (x - x0) / (x1 - x0)
        return y0 + t * (y1 - y0)

    def spawn_position(self) -> tuple[float, float]:
        """Random spawn position inside the visible viewport, near the top."""
        # keep spawn well inside the side HUD panels
        margin = 80
        x_lo = HUD_LEFT_W + margin
        x_hi = WORLD_WIDTH - HUD_RIGHT_W - margin
        x = self._rng.uniform(x_lo, x_hi)
        y = self._rng.uniform(60, 130)
        return x, y
