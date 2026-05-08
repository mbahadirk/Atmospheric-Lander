"""Pygame HUD: real-time telemetry, weather readout, and training metrics."""

import math
import random
import pygame
import numpy as np

from utils.config import (
    SCREEN_W, SCREEN_H, WORLD_WIDTH, WORLD_HEIGHT,
    HUD_LEFT_W, HUD_RIGHT_W, HUD_BOTTOM_H, FPS,
    FUEL_MASS,
)


# ── palette ───────────────────────────────────────────────────────────────────
BG          = (12, 12, 25)
PANEL_BG    = (20, 20, 38)
PANEL_BORD  = (50, 50, 80)
TEXT_MAIN   = (220, 220, 240)
TEXT_DIM    = (130, 130, 160)
GREEN       = (80, 200, 120)
YELLOW      = (240, 200, 60)
RED         = (220, 70, 70)
BLUE        = (80, 160, 240)
ORANGE      = (240, 140, 40)
WHITE       = (255, 255, 255)

MODE_COLORS = {
    "CALM":      (80, 200, 120),
    "WINDY":     (80, 160, 240),
    "STORMY":    (240, 180, 40),
    "HURRICANE": (220, 60, 60),
}

STAGE_COLORS = [GREEN, BLUE, YELLOW, RED]


def _lerp_color(a: tuple, b: tuple, t: float) -> tuple:
    t = max(0.0, min(1.0, t))
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _value_color(value: float) -> tuple:
    """Green→Yellow→Red based on 0..1 intensity."""
    if value < 0.5:
        return _lerp_color(GREEN, YELLOW, value * 2)
    return _lerp_color(YELLOW, RED, (value - 0.5) * 2)


class WindParticle:
    def __init__(self, bounds: pygame.Rect):
        self.bounds = bounds
        self._spawn()

    def _spawn(self):
        self.x = random.uniform(self.bounds.left, self.bounds.right)
        self.y = random.uniform(self.bounds.top, self.bounds.bottom)
        self.life  = random.uniform(0.5, 1.0)
        self.alpha = random.randint(60, 160)

    def update(self, wind_x: float, wind_y: float, dt: float = 1 / 60):
        self.x += wind_x * dt * 3
        self.y += wind_y * dt * 3
        self.life -= dt * 0.8
        if self.life <= 0 or not self.bounds.collidepoint(self.x, self.y):
            self._spawn()

    def draw(self, surf: pygame.Surface) -> None:
        alpha = int(self.alpha * max(0, self.life))
        size  = max(1, int(3 * self.life))
        s = pygame.Surface((size * 2, size * 2), pygame.SRCALPHA)
        pygame.draw.circle(s, (200, 220, 255, alpha), (size, size), size)
        surf.blit(s, (int(self.x) - size, int(self.y) - size))


class Dashboard:
    """Full-screen HUD overlaid over the simulation viewport."""

    VIEWPORT_X = HUD_LEFT_W
    VIEWPORT_Y = 0
    VIEWPORT_W = SCREEN_W - HUD_LEFT_W - HUD_RIGHT_W
    VIEWPORT_H = SCREEN_H - HUD_BOTTOM_H
    N_PARTICLES = 60

    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        pygame.display.set_caption("Atmospheric Lander — RL Dashboard")
        self.clock = pygame.time.Clock()

        self._font_sm  = pygame.font.SysFont("monospace", 12)
        self._font_md  = pygame.font.SysFont("monospace", 14, bold=True)
        self._font_lg  = pygame.font.SysFont("monospace", 18, bold=True)
        self._font_xl  = pygame.font.SysFont("monospace", 22, bold=True)

        viewport_rect = pygame.Rect(self.VIEWPORT_X, self.VIEWPORT_Y,
                                    self.VIEWPORT_W, self.VIEWPORT_H)
        self._particles = [WindParticle(viewport_rect)
                           for _ in range(self.N_PARTICLES)]

        # reward history for sparkline
        self._reward_history: list[float] = []
        self._success_history: list[int]  = []

    # ── public API ────────────────────────────────────────────────────────────

    def render(
        self,
        sim_surface:    pygame.Surface,
        state,
        weather,
        action:         np.ndarray,
        episode:        int,
        total_reward:   float,
        episode_step:   int,
        success_rate:   float,
        curriculum_stage: int,
        loss_info:      dict | None = None,
    ) -> bool:
        """Composite the simulation + HUD panels. Returns False if user quit."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False

        self.screen.fill(BG)

        # ── viewport ──────────────────────────────────────────────────────────
        scaled = pygame.transform.scale(sim_surface,
                                        (self.VIEWPORT_W, self.VIEWPORT_H))
        self.screen.blit(scaled, (self.VIEWPORT_X, self.VIEWPORT_Y))

        # ── wind particles over viewport ───────────────────────────────────
        if weather:
            for p in self._particles:
                p.update(weather.wind_x * 0.6, weather.wind_y * 0.6)
                p.draw(self.screen)

        # ── panels ────────────────────────────────────────────────────────────
        self._draw_left_panel(state, action, weather)
        self._draw_right_panel(weather)
        self._draw_bottom_panel(episode, total_reward, episode_step,
                                success_rate, curriculum_stage, loss_info)

        # ── panel borders ─────────────────────────────────────────────────────
        pygame.draw.line(self.screen, PANEL_BORD,
                         (HUD_LEFT_W, 0), (HUD_LEFT_W, SCREEN_H - HUD_BOTTOM_H), 1)
        pygame.draw.line(self.screen, PANEL_BORD,
                         (SCREEN_W - HUD_RIGHT_W, 0),
                         (SCREEN_W - HUD_RIGHT_W, SCREEN_H - HUD_BOTTOM_H), 1)
        pygame.draw.line(self.screen, PANEL_BORD,
                         (0, SCREEN_H - HUD_BOTTOM_H),
                         (SCREEN_W, SCREEN_H - HUD_BOTTOM_H), 1)

        pygame.display.flip()
        self.clock.tick(FPS)
        return True

    # ── left panel (telemetry bars) ───────────────────────────────────────────

    def _draw_left_panel(self, state, action, weather) -> None:
        x0 = 8
        y0 = 10
        W  = HUD_LEFT_W - 16

        self._label("TELEMETRY", x0, y0, self._font_md, TEXT_MAIN)
        y0 += 24

        if state is None:
            return

        vy_norm  = min(abs(state.vy) / 20, 1.0)
        vx_norm  = min(abs(state.vx) / 20, 1.0)
        ang_norm = min(abs(state.angle) / math.pi, 1.0)
        fuel_frac = state.fuel / FUEL_MASS

        self._bar(x0, y0, W, "VY",  vy_norm,  _value_color(vy_norm),
                  f"{state.vy:+.1f} m/s"); y0 += 36
        self._bar(x0, y0, W, "VX",  vx_norm,  _value_color(vx_norm),
                  f"{state.vx:+.1f} m/s"); y0 += 36
        self._bar(x0, y0, W, "ANG", ang_norm, _value_color(ang_norm),
                  f"{math.degrees(state.angle):.1f}°"); y0 += 36
        self._bar(x0, y0, W, "FUEL", 1 - fuel_frac,
                  _lerp_color(GREEN, RED, 1 - fuel_frac),
                  f"{state.fuel:.0f} kg"); y0 += 36

        # thrust bars
        self._label("THRUST", x0, y0, self._font_sm, TEXT_DIM); y0 += 16
        main_f  = float(action[0]) if action is not None else 0.0
        left_f  = (float(action[1]) + 1) / 2 if action is not None else 0.5
        right_f = (float(action[2]) + 1) / 2 if action is not None else 0.5

        self._bar(x0, y0, W, "MAIN", main_f,  ORANGE, f"{main_f*100:.0f}%"); y0 += 30
        self._bar(x0, y0, W, "L",    left_f,  BLUE,   f"{float(action[1] if action is not None else 0):+.2f}"); y0 += 30
        self._bar(x0, y0, W, "R",    right_f, BLUE,   f"{float(action[2] if action is not None else 0):+.2f}"); y0 += 30

        # leg contact indicator
        y0 += 8
        lc = state.left_contact
        rc = state.right_contact
        pygame.draw.circle(self.screen, GREEN if lc else RED, (x0 + 12, y0 + 6), 6)
        pygame.draw.circle(self.screen, GREEN if rc else RED, (x0 + 30, y0 + 6), 6)
        self._label("L  R  LEGS", x0, y0 + 14, self._font_sm, TEXT_DIM)

    # ── right panel (weather) ─────────────────────────────────────────────────

    def _draw_right_panel(self, weather) -> None:
        x0 = SCREEN_W - HUD_RIGHT_W + 8
        y0 = 10
        W  = HUD_RIGHT_W - 16

        self._label("WEATHER", x0, y0, self._font_md, TEXT_MAIN); y0 += 24

        if weather is None:
            return

        mode_col = MODE_COLORS.get(weather.mode_name, WHITE)
        self._label(weather.mode_name, x0, y0, self._font_lg, mode_col); y0 += 26

        # wind vector arrow
        cx = x0 + W // 2
        cy = y0 + 40
        pygame.draw.circle(self.screen, PANEL_BG, (cx, cy), 36)
        pygame.draw.circle(self.screen, PANEL_BORD, (cx, cy), 36, 1)

        wscale = 36 / 20
        ex = cx + int(weather.wind_x * wscale)
        ey = cy + int(weather.wind_y * wscale)
        if math.hypot(weather.wind_x, weather.wind_y) > 0.5:
            pygame.draw.line(self.screen, BLUE, (cx, cy), (ex, ey), 2)
            self._arrowhead(self.screen, (cx, cy), (ex, ey), BLUE, 6)

        y0 += 88
        spd = math.hypot(weather.wind_x, weather.wind_y)
        self._label(f"WX {weather.wind_x:+.1f}", x0, y0, self._font_sm, TEXT_DIM); y0 += 16
        self._label(f"WY {weather.wind_y:+.1f}", x0, y0, self._font_sm, TEXT_DIM); y0 += 16
        self._label(f"SPD {spd:.1f}",            x0, y0, self._font_sm, TEXT_DIM); y0 += 24

        turb = weather.turbulence
        self._bar(x0, y0, W, "TURB", turb, _value_color(turb),
                  f"{turb:.2f}"); y0 += 36

        # turbulence waveform (simulated)
        wave_y = y0 + 20
        for i in range(W):
            t = i / W * 4 * math.pi
            amp = int(12 * turb * math.sin(t + pygame.time.get_ticks() * 0.005))
            pygame.draw.line(self.screen,
                             _value_color(turb),
                             (x0 + i, wave_y),
                             (x0 + i, wave_y + amp), 1)

    # ── bottom panel (training metrics) ───────────────────────────────────────

    def _draw_bottom_panel(
        self, episode, total_reward, episode_step,
        success_rate, curriculum_stage, loss_info
    ) -> None:
        y0 = SCREEN_H - HUD_BOTTOM_H + 8
        x0 = 8
        col_w = SCREEN_W // 5

        # update reward history
        self._reward_history.append(total_reward)
        if len(self._reward_history) > col_w:
            self._reward_history.pop(0)

        items = [
            ("EP",     f"{episode}"),
            ("STEP",   f"{episode_step}"),
            ("REWARD", f"{total_reward:+.1f}"),
            ("SUCCESS",f"{success_rate*100:.1f}%"),
            ("STAGE",  str(curriculum_stage)),
        ]
        for i, (label, val) in enumerate(items):
            xc = x0 + i * col_w + col_w // 2
            self._label(label, xc - 20, y0,      self._font_sm, TEXT_DIM)
            self._label(val,   xc - 20, y0 + 16, self._font_lg,
                        STAGE_COLORS[min(curriculum_stage, 3)])

        # loss info
        if loss_info:
            lx = SCREEN_W - 280
            ly = y0
            for key, val in loss_info.items():
                self._label(f"{key}: {val:.4f}", lx, ly, self._font_sm, TEXT_DIM)
                ly += 16

    # ── drawing helpers ───────────────────────────────────────────────────────

    def _label(self, text: str, x: int, y: int, font, color) -> None:
        surf = font.render(text, True, color)
        self.screen.blit(surf, (x, y))

    def _bar(self, x: int, y: int, w: int, label: str, frac: float,
             color: tuple, value_text: str = "") -> None:
        """Draw a labelled progress bar."""
        bar_h = 10
        label_surf = self._font_sm.render(label, True, TEXT_DIM)
        self.screen.blit(label_surf, (x, y))

        bx = x + 36
        bw = w - 36
        pygame.draw.rect(self.screen, (40, 40, 60), (bx, y + 1, bw, bar_h), 0, 3)
        fill = max(0, int(bw * frac))
        if fill > 0:
            pygame.draw.rect(self.screen, color, (bx, y + 1, fill, bar_h), 0, 3)
        pygame.draw.rect(self.screen, PANEL_BORD, (bx, y + 1, bw, bar_h), 1, 3)

        if value_text:
            val_surf = self._font_sm.render(value_text, True, TEXT_MAIN)
            self.screen.blit(val_surf, (bx + bw + 4, y))

    @staticmethod
    def _arrowhead(surf, start, end, color, size) -> None:
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = math.hypot(dx, dy)
        if length < 1:
            return
        ux, uy = dx / length, dy / length
        px, py = -uy, ux
        p1 = (end[0] - ux * size + px * size // 2,
              end[1] - uy * size + py * size // 2)
        p2 = (end[0] - ux * size - px * size // 2,
              end[1] - uy * size - py * size // 2)
        pygame.draw.polygon(surf, color, [end, p1, p2])

    def close(self) -> None:
        pygame.quit()
