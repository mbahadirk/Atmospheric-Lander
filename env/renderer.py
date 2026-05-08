"""Beautiful 2-D world renderer: sky gradient, stars, rocket, exhaust, HUD.

Coordinate convention (matches physics):
  x→ right, y→ down,  angle = 0 → rocket upright (nose toward -y),
  positive angle = clockwise tilt in screen.

  Body→world rotation matrix (CW by θ in screen coords):
      [ cos θ,  -sin θ ]
      [ sin θ,   cos θ ]
"""

import math
import random
import pygame

from utils.config import (
    FUEL_MASS, FPS,
    SCREEN_W, SCREEN_H, HUD_LEFT_W, HUD_RIGHT_W, HUD_BOTTOM_H,
    LANDER_WIDTH, LANDER_HEIGHT,
    LAND_VEL_MAX, CRASH_VEL,
)


# ── colour palette ───────────────────────────────────────────────────────────
C_SPACE_TOP    = (4,   4,   14)
C_SPACE_MID    = (8,   15,  45)
C_ATMO         = (25,  60,  120)
C_SKY          = (70,  130, 190)
C_HAZE         = (110, 160, 210)
C_GROUND_TOP   = (78,  68,  52)
C_GROUND_FILL  = (50,  42,  32)
C_GROUND_EDGE  = (102, 88,  64)
C_PANEL_BG     = (8,   8,   22,  185)
C_PANEL_BORD   = (60,  60,  95)
C_TEXT         = (220, 225, 255)
C_TEXT_DIM     = (135, 140, 175)
C_GREEN        = (80,  205, 120)
C_YELLOW       = (240, 200, 55)
C_RED          = (220, 65,  65)
C_BLUE         = (80,  160, 245)
C_ORANGE       = (250, 140, 35)

MODE_COLORS = {
    "CALM":      C_GREEN,
    "WINDY":     C_BLUE,
    "STORMY":    C_YELLOW,
    "HURRICANE": C_RED,
}


def _lerp(a, b, t):
    t = max(0.0, min(1.0, t))
    return a + (b - a) * t


def _lerp_color(a, b, t):
    return tuple(int(_lerp(a[i], b[i], t)) for i in range(3))


def _speed_color(val, threshold):
    t = min(val / max(threshold, 1e-3), 1.0)
    if t < 0.5:
        return _lerp_color(C_GREEN, C_YELLOW, t * 2)
    return _lerp_color(C_YELLOW, C_RED, (t - 0.5) * 2)


def _fuel_color(fuel):
    frac = fuel / FUEL_MASS
    if frac > 0.5:
        return C_GREEN
    if frac > 0.25:
        return C_YELLOW
    return C_RED


class GameRenderer:
    """Pygame renderer — call render() every frame."""

    def __init__(self, width: int = SCREEN_W, height: int = SCREEN_H):
        if not pygame.get_init():
            pygame.init()
        if not pygame.font.get_init():
            pygame.font.init()
        self.W = width
        self.H = height
        self.HUD_LEFT   = HUD_LEFT_W
        self.HUD_RIGHT  = HUD_RIGHT_W
        self.HUD_BOTTOM = HUD_BOTTOM_H

        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Atmospheric Lander — RL Training")
        self.clock = pygame.time.Clock()

        self._sky_surf  = self._make_sky()
        self._stars     = self._make_stars()
        self._rocket    = self._make_rocket(LANDER_WIDTH, LANDER_HEIGHT)
        # nozzle exit relative to rocket-sprite-centre, in body coords (0, +hh)
        self._nozzle_offset = LANDER_HEIGHT / 2.0

        self._particles = [self._new_particle() for _ in range(120)]
        self._tick = 0

        self._font_sm = pygame.font.SysFont("consolas", 12)
        self._font_md = pygame.font.SysFont("consolas", 14, bold=True)
        self._font_lg = pygame.font.SysFont("consolas", 18, bold=True)

    # ── public API ────────────────────────────────────────────────────────────

    def handle_events(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False
        return True

    def render(self, state, terrain, weather, action, hud_data: dict | None = None) -> bool:
        if not self.handle_events():
            return False
        self._tick += 1
        hud_data = hud_data or {}

        # world layers
        self.screen.blit(self._sky_surf, (0, 0))
        self._draw_stars()
        self._draw_terrain(terrain)
        self._draw_platform(terrain)

        if state is not None:
            self._draw_target_line(state, terrain)
            self._draw_exhaust(state, action)
            self._draw_rocket_sprite(state)

        self._draw_wind_particles(weather)

        # HUD overlay
        self._draw_left_hud(state, action)
        self._draw_right_hud(weather)
        self._draw_bottom_hud(hud_data)

        pygame.display.flip()
        self.clock.tick(FPS)
        return True

    def close(self):
        pygame.quit()

    # ── pre-rendered assets ───────────────────────────────────────────────────

    def _make_sky(self) -> pygame.Surface:
        surf = pygame.Surface((self.W, self.H))
        stops = [
            (0.00, C_SPACE_TOP),
            (0.22, C_SPACE_MID),
            (0.48, C_ATMO),
            (0.72, C_SKY),
            (0.92, C_HAZE),
            (1.00, C_HAZE),
        ]
        for y in range(self.H):
            t = y / self.H
            col = C_HAZE
            for i in range(len(stops) - 1):
                t0, c0 = stops[i]
                t1, c1 = stops[i + 1]
                if t0 <= t <= t1:
                    col = _lerp_color(c0, c1, (t - t0) / (t1 - t0))
                    break
            pygame.draw.line(surf, col, (0, y), (self.W, y))
        return surf

    def _make_stars(self) -> list:
        rng = random.Random(1234)
        stars = []
        for _ in range(240):
            x = rng.randint(0, self.W)
            y = rng.randint(0, int(self.H * 0.55))
            size = rng.choice([1, 1, 1, 2, 2, 3])
            b    = rng.randint(140, 255)
            stars.append((x, y, size, b))
        return stars

    def _make_rocket(self, body_w: int, body_h: int) -> pygame.Surface:
        """Draw rocket pointing UP, centred. Body height = LANDER_HEIGHT.

        Sprite total height adds legs below the body, so we render the body
        in [center-h/2 .. center+h/2] and legs slightly below center+h/2.
        Nozzle EXIT sits exactly at center+h/2 → matches physics LANDER_HEIGHT/2.
        """
        body_w = max(20, int(body_w))
        body_h = max(40, int(body_h))

        # add some padding for legs that splay outward + below
        leg_below = 6
        leg_outboard = 10
        W = body_w + leg_outboard * 2 + 4
        H = body_h + leg_below + 8           # tiny top padding too

        surf = pygame.Surface((W, H), pygame.SRCALPHA)
        cx   = W // 2
        cy   = H // 2                        # this is the physics centre

        # measurements relative to centre
        nose_top    = cy - body_h // 2                   # nose tip
        body_top    = nose_top + int(body_h * 0.30)
        body_bot    = cy + body_h // 2 - int(body_h * 0.10)  # before nozzle bell
        nozzle_exit = cy + body_h // 2                   # bottom of nozzle

        bw = body_w // 2

        # ── nose cone ─────────────────────────────────────────────────────────
        nose = [(cx, nose_top),
                (cx - bw + 2, body_top),
                (cx + bw - 2, body_top)]
        pygame.draw.polygon(surf, (220, 220, 240), nose)
        # highlight stripe
        pygame.draw.polygon(surf, (245, 245, 255),
                            [(cx, nose_top),
                             (cx - 3, nose_top + (body_top - nose_top) // 2),
                             (cx + 3, nose_top + (body_top - nose_top) // 2)])
        pygame.draw.polygon(surf, (160, 160, 190), nose, 1)

        # ── main body ─────────────────────────────────────────────────────────
        body = [(cx - bw + 2, body_top),
                (cx + bw - 2, body_top),
                (cx + bw,     body_bot),
                (cx - bw,     body_bot)]
        pygame.draw.polygon(surf, (200, 200, 220), body)
        # left side highlight
        pygame.draw.polygon(surf, (220, 220, 240),
                            [(cx - bw + 2, body_top),
                             (cx - 2,      body_top),
                             (cx - 2,      body_bot),
                             (cx - bw,     body_bot)])
        pygame.draw.polygon(surf, (110, 110, 140), body, 1)

        # ── porthole window ───────────────────────────────────────────────────
        win_y = body_top + (body_bot - body_top) // 3
        pygame.draw.ellipse(surf, (70, 155, 220), (cx - 7, win_y - 5, 14, 10))
        pygame.draw.ellipse(surf, (170, 215, 255), (cx - 5, win_y - 4, 6, 6))
        pygame.draw.ellipse(surf, (110, 110, 140), (cx - 7, win_y - 5, 14, 10), 1)

        # ── stability fins ────────────────────────────────────────────────────
        fin_top = body_top + (body_bot - body_top) // 3
        fin_bot = body_bot - 3
        pygame.draw.polygon(surf, (175, 175, 200),
                            [(cx - bw + 1, fin_top),
                             (cx - bw - 6, fin_bot),
                             (cx - bw + 1, fin_bot)])
        pygame.draw.polygon(surf, (175, 175, 200),
                            [(cx + bw - 1, fin_top),
                             (cx + bw + 6, fin_bot),
                             (cx + bw - 1, fin_bot)])

        # ── thrust skirt + nozzle bell (ends at nozzle_exit) ──────────────────
        skirt_top_w = bw
        skirt_bot_w = bw - 3
        skirt = [(cx - skirt_top_w, body_bot),
                 (cx + skirt_top_w, body_bot),
                 (cx + skirt_bot_w, body_bot + (nozzle_exit - body_bot) // 2),
                 (cx - skirt_bot_w, body_bot + (nozzle_exit - body_bot) // 2)]
        pygame.draw.polygon(surf, (140, 140, 160), skirt)
        pygame.draw.polygon(surf, (90, 90, 115), skirt, 1)

        bell_top = body_bot + (nozzle_exit - body_bot) // 2
        bell = [(cx - skirt_bot_w, bell_top),
                (cx + skirt_bot_w, bell_top),
                (cx + skirt_bot_w + 2, nozzle_exit),
                (cx - skirt_bot_w - 2, nozzle_exit)]
        pygame.draw.polygon(surf, (105, 105, 130), bell)
        pygame.draw.polygon(surf, (60, 60, 85), bell, 1)

        # ── landing legs ──────────────────────────────────────────────────────
        # foot pad sits slightly below the nozzle exit, slightly outside body
        leg_top_y    = body_bot - 2
        foot_y       = nozzle_exit + leg_below - 1
        foot_dx_in   = bw + 4
        foot_dx_out  = bw + leg_outboard
        leg_l = [(cx - bw,         leg_top_y),
                 (cx - foot_dx_out, foot_y - 4),
                 (cx - foot_dx_out, foot_y),
                 (cx - foot_dx_in,  foot_y)]
        pygame.draw.polygon(surf, (155, 155, 180), leg_l)
        pygame.draw.polygon(surf, (95,  95,  120), leg_l, 1)
        pygame.draw.line(surf, (200, 200, 220),
                         (cx - foot_dx_out - 1, foot_y),
                         (cx - foot_dx_in  + 1, foot_y), 3)

        leg_r = [(cx + bw,         leg_top_y),
                 (cx + foot_dx_out, foot_y - 4),
                 (cx + foot_dx_out, foot_y),
                 (cx + foot_dx_in,  foot_y)]
        pygame.draw.polygon(surf, (155, 155, 180), leg_r)
        pygame.draw.polygon(surf, (95,  95,  120), leg_r, 1)
        pygame.draw.line(surf, (200, 200, 220),
                         (cx + foot_dx_out + 1, foot_y),
                         (cx + foot_dx_in  - 1, foot_y), 3)

        return surf

    # ── drawing helpers ───────────────────────────────────────────────────────

    def _draw_stars(self):
        t = self._tick
        for x, y, size, base_b in self._stars:
            twinkle = int(base_b * (0.72 + 0.28 * math.sin(t * 0.04 + x * 0.11)))
            twinkle = max(0, min(255, twinkle))
            pygame.draw.circle(self.screen, (twinkle, twinkle, twinkle),
                               (x, y), size)

    def _draw_terrain(self, terrain):
        if terrain is None or len(terrain.poly_points) < 3:
            return
        pts = terrain.poly_points
        pygame.draw.polygon(self.screen, C_GROUND_FILL, pts)
        edge = pts[:-2]
        if len(edge) >= 2:
            pygame.draw.lines(self.screen, C_GROUND_TOP, False, edge, 3)
            pygame.draw.lines(self.screen, C_GROUND_EDGE, False, edge, 1)

    def _draw_platform(self, terrain):
        if terrain is None:
            return
        px1, _, px2, py2 = terrain.platform_rect
        pw = int(px2 - px1)

        # stand under the pad
        pygame.draw.rect(self.screen, (60, 60, 75),
                         (int(px1) + 4, int(py2),
                          pw - 8, terrain.ground_y - int(py2) + 2))
        # main pad
        pygame.draw.rect(self.screen, (175, 175, 60),
                         (int(px1), int(py2) - 12, pw, 12))
        pygame.draw.rect(self.screen, (220, 220, 90),
                         (int(px1), int(py2) - 13, pw, 3))
        # centre cross
        cx = int((px1 + px2) / 2); cy = int(py2) - 7
        pygame.draw.line(self.screen, (255, 255, 255),
                         (cx - 9, cy), (cx + 9, cy), 2)
        pygame.draw.line(self.screen, (255, 255, 255),
                         (cx, cy - 7), (cx, cy + 7), 2)
        # blinking approach lights
        blink = (self._tick // 18) % 2
        for lx in [int(px1) + 6, int(px2) - 6]:
            col = (255, 80, 80) if blink else (90, 35, 35)
            pygame.draw.circle(self.screen, col, (lx, int(py2) - 16), 5)
            if blink:
                glow = pygame.Surface((24, 24), pygame.SRCALPHA)
                pygame.draw.circle(glow, (255, 80, 80, 60), (12, 12), 12)
                self.screen.blit(glow, (lx - 12, int(py2) - 28))

    def _draw_target_line(self, state, terrain):
        tx, ty = terrain.platform_x, terrain.platform_y
        sx, sy = state.x, state.y
        dist = math.hypot(tx - sx, ty - sy)
        if dist < 6:
            return
        steps = max(2, int(dist / 18))
        for i in range(0, steps, 2):
            t0, t1 = i / steps, (i + 1) / steps
            x1 = int(sx + (tx - sx) * t0); y1 = int(sy + (ty - sy) * t0)
            x2 = int(sx + (tx - sx) * t1); y2 = int(sy + (ty - sy) * t1)
            alpha = max(35, int(90 * (1 - dist / 900)))
            pygame.draw.line(self.screen, (90, 150, 240),
                             (x1, y1), (x2, y2), 1)
            # antialias dot at segment end
            pygame.draw.circle(self.screen, (140, 190, 255), (x2, y2), 1)

    # ── exhaust / thrust effects ──────────────────────────────────────────────

    def _draw_exhaust(self, state, action):
        if action is None:
            return
        thrust    = float(max(0.0, min(1.0, action[0])))
        left_cmd  = float(max(-1.0, min(1.0, action[1])))
        right_cmd = float(max(-1.0, min(1.0, action[2])))

        cos_a = math.cos(state.angle)
        sin_a = math.sin(state.angle)
        D     = self._nozzle_offset           # distance centre→nozzle exit

        # nozzle exit position in world (body offset (0, +D) rotated)
        nx = state.x + 0.0 * cos_a - D * sin_a       # = state.x - D*sin_a
        ny = state.y + 0.0 * sin_a + D * cos_a       # = state.y + D*cos_a

        # axis "down" (away from nose) and "right" perpendicular in world
        down_x, down_y = -sin_a, cos_a
        perp_x, perp_y =  cos_a, sin_a

        # ── main engine flame ─────────────────────────────────────────────────
        if thrust > 0.02:
            base_len = 22 + 60 * thrust
            flicker  = random.uniform(0.85, 1.15)
            length   = base_len * flicker

            # layered flames (inner→outer)
            layers = [
                ((255, 255, 220, 220), length * 0.30, max(2, int(D * 0.18))),
                ((255, 215,  90, 210), length * 0.55, max(3, int(D * 0.27))),
                ((255, 130,  35, 195), length * 0.80, max(4, int(D * 0.34))),
                ((205,  60,  20, 175), length * 1.00, max(5, int(D * 0.40))),
            ]
            flame_surf = pygame.Surface((self.W, self.H), pygame.SRCALPHA)
            for color, ll, half_w in layers:
                # base corners ± half_w * perp
                bx1 = nx + half_w * perp_x; by1 = ny + half_w * perp_y
                bx2 = nx - half_w * perp_x; by2 = ny - half_w * perp_y
                # tip + small wobble
                tip_x = nx + ll * down_x + random.uniform(-2, 2)
                tip_y = ny + ll * down_y + random.uniform(-2, 2)
                pts = [(int(bx1), int(by1)),
                       (int(bx2), int(by2)),
                       (int(tip_x), int(tip_y))]
                pygame.draw.polygon(flame_surf, color, pts)
            self.screen.blit(flame_surf, (0, 0))

            # glow halo around nozzle
            glow_r = max(8, int(20 * thrust))
            gs = pygame.Surface((glow_r * 2, glow_r * 2), pygame.SRCALPHA)
            pygame.draw.circle(gs, (255, 175, 60, 90),
                               (glow_r, glow_r), glow_r)
            self.screen.blit(gs, (int(nx) - glow_r, int(ny) - glow_r))

        # ── side thruster puffs ───────────────────────────────────────────────
        # thrusters are mounted on the body, slightly above the nozzle
        side_offset_axis = D * 0.55          # how far above centre? actually below
        side_offset_perp = LANDER_WIDTH / 2 + 2

        for sign, cmd in [(-1, left_cmd), (1, right_cmd)]:
            if abs(cmd) < 0.08:
                continue
            # thruster mount in world: centre + sign*perp*offset_perp
            #                                  + down*offset_axis*0.3 (slightly down)
            tx = state.x + sign * side_offset_perp * perp_x \
                         + side_offset_axis * 0.25 * down_x
            ty = state.y + sign * side_offset_perp * perp_y \
                         + side_offset_axis * 0.25 * down_y
            # exhaust direction is OUTWARD (sign * perp) — push reaction is inward
            dir_x = sign * perp_x
            dir_y = sign * perp_y

            puff_len = 16 * abs(cmd)
            for _ in range(5):
                r = random.uniform(0.3, 1.0)
                ex = tx + dir_x * puff_len * r + random.uniform(-2, 2)
                ey = ty + dir_y * puff_len * r + random.uniform(-2, 2)
                size  = random.randint(2, 5)
                alpha = random.randint(80, 180)
                ps = pygame.Surface((size * 2 + 1, size * 2 + 1),
                                     pygame.SRCALPHA)
                pygame.draw.circle(ps, (255, 180, 80, alpha),
                                   (size, size), size)
                self.screen.blit(ps, (int(ex) - size, int(ey) - size))

    def _draw_rocket_sprite(self, state):
        # state.angle: +ve = clockwise tilt in screen.
        # pygame.transform.rotate is CCW-positive, so pass -angle_deg.
        angle_deg = math.degrees(state.angle)
        rotated = pygame.transform.rotate(self._rocket, -angle_deg)
        rect    = rotated.get_rect(center=(int(state.x), int(state.y)))
        self.screen.blit(rotated, rect)

    # ── wind particles ────────────────────────────────────────────────────────

    def _new_particle(self) -> dict:
        return {
            "x":    random.uniform(0, self.W),
            "y":    random.uniform(0, self.H * 0.85),
            "life": random.uniform(0.3, 1.0),
            "size": random.randint(1, 3),
        }

    def _draw_wind_particles(self, weather):
        if weather is None:
            return
        wx, wy, turb = weather.wind_x, weather.wind_y, weather.turbulence
        speed = math.hypot(wx, wy)
        if speed < 0.5 and turb < 0.05:
            return
        dt = 1 / FPS
        for p in self._particles:
            p["x"] += wx * dt * 5 + random.gauss(0, turb * 2)
            p["y"] += wy * dt * 5 + random.gauss(0, turb)
            p["life"] -= dt * (0.5 + turb * 0.6)
            if (p["life"] <= 0 or p["x"] < -10 or p["x"] > self.W + 10
                    or p["y"] < -10 or p["y"] > self.H + 10):
                p.update(self._new_particle())
                continue
            alpha = int(140 * p["life"] * min(1.0, speed / 8 + turb))
            if alpha < 8:
                continue
            sz = p["size"]
            ps = pygame.Surface((sz * 2 + 1, sz * 2 + 1), pygame.SRCALPHA)
            pygame.draw.circle(ps, (200, 220, 255, alpha), (sz, sz), sz)
            self.screen.blit(ps, (int(p["x"]) - sz, int(p["y"]) - sz))

    # ── HUD ───────────────────────────────────────────────────────────────────

    def _panel(self, x, y, w, h):
        s = pygame.Surface((w, h), pygame.SRCALPHA)
        s.fill(C_PANEL_BG)
        self.screen.blit(s, (x, y))
        pygame.draw.rect(self.screen, C_PANEL_BORD, (x, y, w, h), 1)

    def _text(self, txt, x, y, font, color=C_TEXT):
        self.screen.blit(font.render(txt, True, color), (x, y))

    def _bar(self, x, y, w, h, frac, color, label=""):
        lw = 0
        if label:
            ls = self._font_sm.render(label, True, C_TEXT_DIM)
            self.screen.blit(ls, (x, y))
            lw = 38
        bx = x + lw; bw = w - lw
        pygame.draw.rect(self.screen, (25, 25, 45), (bx, y + 1, bw, h), 0, 2)
        fill = max(0, int(bw * max(0.0, min(1.0, frac))))
        if fill > 0:
            pygame.draw.rect(self.screen, color, (bx, y + 1, fill, h), 0, 2)
        pygame.draw.rect(self.screen, C_PANEL_BORD,
                         (bx, y + 1, bw, h), 1, 2)

    def _draw_left_hud(self, state, action):
        W = self.HUD_LEFT
        self._panel(0, 0, W, self.H - self.HUD_BOTTOM)
        y = 8
        self._text("FLIGHT DATA", 8, y, self._font_md, (180, 200, 255))
        y += 22

        if state is None:
            return

        vy_c  = _speed_color(abs(state.vy), CRASH_VEL)
        vx_c  = _speed_color(abs(state.vx), CRASH_VEL)
        ang   = math.degrees(state.angle)
        ang_c = _speed_color(abs(ang), 25)

        self._text(f"VY  {state.vy:+7.2f} m/s", 8, y, self._font_sm, vy_c); y += 17
        self._text(f"VX  {state.vx:+7.2f} m/s", 8, y, self._font_sm, vx_c); y += 17
        alt = max(0, int(state.y))
        self._text(f"ALT {alt:7d} px",          8, y, self._font_sm);       y += 17
        self._text(f"ANG {ang:+7.1f} deg",       8, y, self._font_sm, ang_c); y += 17
        self._text(f"FUEL {state.fuel:6.0f} kg", 8, y, self._font_sm,
                   _fuel_color(state.fuel));                                  y += 22

        speed = state.speed
        self._bar(8, y, W - 16, 9, speed / max(CRASH_VEL, 1),
                  _speed_color(speed, LAND_VEL_MAX), "SPD"); y += 22
        # FIX: bar now shows REMAINING fuel (was inverted).
        self._bar(8, y, W - 16, 9, state.fuel / FUEL_MASS,
                  _fuel_color(state.fuel), "FUEL");          y += 24

        if action is not None:
            self._text("THRUST", 8, y, self._font_sm, C_TEXT_DIM); y += 16
            self._bar(8, y, W - 16, 7, float(action[0]),
                      C_ORANGE, "MAIN"); y += 18
            lf = (float(action[1]) + 1) / 2
            rf = (float(action[2]) + 1) / 2
            hw = (W - 16 - 38) // 2
            self._bar(8,             y, 38 + hw, 7, lf, C_BLUE, "L")
            self._bar(8 + 38 + hw + 4, y, hw - 2, 7, rf, C_BLUE)
            y += 22

            # leg contact indicators
            lc = state.left_contact; rc = state.right_contact
            pygame.draw.circle(self.screen,
                               C_GREEN if lc else C_RED, (20, y + 8), 7)
            pygame.draw.circle(self.screen,
                               C_GREEN if rc else C_RED, (44, y + 8), 7)
            self._text("L    R   LEGS", 8, y + 18,
                       self._font_sm, C_TEXT_DIM)

    def _draw_right_hud(self, weather):
        x0 = self.W - self.HUD_RIGHT
        W  = self.HUD_RIGHT
        H  = self.H - self.HUD_BOTTOM
        self._panel(x0, 0, W, H)

        y = 8; xb = x0 + 8; wb = W - 16
        self._text("WEATHER", xb, y, self._font_md, (180, 200, 255)); y += 22

        if weather is None:
            return

        mc = MODE_COLORS.get(weather.mode_name, C_TEXT)
        self._text(weather.mode_name, xb, y, self._font_lg, mc); y += 26

        spd = math.hypot(weather.wind_x, weather.wind_y)
        self._text(f"WX  {weather.wind_x:+.2f}", xb, y, self._font_sm); y += 16
        self._text(f"WY  {weather.wind_y:+.2f}", xb, y, self._font_sm); y += 16
        self._text(f"SPD {spd:.2f}",             xb, y, self._font_sm); y += 20

        self._bar(xb, y, wb, 9, weather.turbulence,
                  _speed_color(weather.turbulence, 0.6), "TURB"); y += 26

        # compass
        cx = x0 + W // 2
        cy = y + 38; r = 34
        pygame.draw.circle(self.screen, (18, 18, 38), (cx, cy), r)
        pygame.draw.circle(self.screen, C_PANEL_BORD, (cx, cy), r, 1)
        for deg in range(0, 360, 45):
            rad = math.radians(deg)
            ix = cx + int((r - 5) * math.sin(rad))
            iy = cy - int((r - 5) * math.cos(rad))
            ox = cx + int(r * math.sin(rad))
            oy = cy - int(r * math.cos(rad))
            pygame.draw.line(self.screen, C_PANEL_BORD, (ix, iy), (ox, oy), 1)
        self._text("N", cx - 4, cy - r + 2, self._font_sm, C_TEXT_DIM)

        if spd > 0.3:
            scale = min(spd / 18.0, 1.0) * (r - 6)
            ex = cx + int(weather.wind_x / max(spd, 1e-3) * scale)
            ey = cy + int(weather.wind_y / max(spd, 1e-3) * scale)
            pygame.draw.line(self.screen, C_BLUE, (cx, cy), (ex, ey), 2)
            pygame.draw.circle(self.screen, C_BLUE, (ex, ey), 4)

        # turbulence wave
        y += r * 2 + 12
        wave_w = wb; wave_y = y + 18
        if y + 22 < H - 10:
            for i in range(wave_w):
                amp = int(10 * weather.turbulence
                          * math.sin(i * 0.2 + self._tick * 0.12))
                pygame.draw.line(self.screen, mc,
                                 (xb + i, wave_y),
                                 (xb + i, wave_y + amp), 1)

    def _draw_bottom_hud(self, hud_data: dict):
        H  = self.HUD_BOTTOM
        y0 = self.H - H
        self._panel(0, y0, self.W, H)
        if not hud_data:
            return

        labels = ["EPISODE", "STEP", "REWARD", "SUCCESS", "STAGE", "TOTAL STEPS"]
        values = [
            str(hud_data.get("episode", 0)),
            str(hud_data.get("ep_step", 0)),
            f"{hud_data.get('reward', 0.0):+.1f}",
            f"{hud_data.get('success_rate', 0.0) * 100:.1f}%",
            str(hud_data.get("stage", 0)),
            f"{hud_data.get('total_steps', 0):,}",
        ]
        stage_colors = [C_GREEN, C_BLUE, C_YELLOW, C_RED]
        sc = stage_colors[min(int(hud_data.get("stage", 0)), 3)]

        col_w = self.W // len(labels)
        for i, (lbl, val) in enumerate(zip(labels, values)):
            xc = i * col_w + col_w // 2
            ls = self._font_sm.render(lbl, True, C_TEXT_DIM)
            vs = self._font_md.render(val, True,
                                       sc if lbl == "STAGE" else C_TEXT)
            self.screen.blit(ls, (xc - ls.get_width() // 2, y0 + 6))
            self.screen.blit(vs, (xc - vs.get_width() // 2, y0 + 22))

        losses = hud_data.get("losses")
        if losses:
            lx = self.HUD_LEFT + 12
            ly = y0 + 44
            for k, v in losses.items():
                self._text(f"{k}: {v:+.4f}", lx, ly, self._font_sm, C_TEXT_DIM)
                lx += 165
