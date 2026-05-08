"""Rigid-body 2-D physics in pygame screen coordinates (y↓).

Coordinate conventions
----------------------
  x        : rightward positive
  y        : downward  positive   (pygame standard)
  angle    : 0 → upright (nose up, toward -y); positive = clockwise tilt
  gravity  : +y direction
  body→world rotation matrix (CW by θ in screen):
      [ cos θ,  -sin θ ]
      [ sin θ,   cos θ ]
  → nose offset (0, -hh) maps to ( hh sin θ, -hh cos θ)
  → nozzle offset (0, +hh) maps to (-hh sin θ,  hh cos θ)
"""

import math
import numpy as np

from utils.config import (
    GRAVITY, LANDER_MASS, FUEL_MASS,
    MAIN_THRUST, SIDE_THRUST, FUEL_MAIN, FUEL_SIDE,
    LANDER_WIDTH, LANDER_HEIGHT, DT,
    LAND_VEL_MAX, LAND_ANG_MAX, CRASH_VEL, CRASH_ANG,
)


class LanderState:
    __slots__ = [
        "x", "y", "vx", "vy", "angle", "ang_vel",
        "fuel", "left_contact", "right_contact",
    ]

    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y
        self.vx = 0.0
        self.vy = 0.0
        self.angle = 0.0
        self.ang_vel = 0.0
        self.fuel = FUEL_MASS
        self.left_contact = False
        self.right_contact = False

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)

    def copy(self) -> "LanderState":
        s = LanderState(self.x, self.y)
        s.vx = self.vx; s.vy = self.vy
        s.angle = self.angle; s.ang_vel = self.ang_vel
        s.fuel = self.fuel
        s.left_contact = self.left_contact
        s.right_contact = self.right_contact
        return s


class PhysicsEngine:
    """Rigid-body 2-D physics."""

    INERTIA = LANDER_MASS * (LANDER_HEIGHT ** 2) / 12.0

    def __init__(self, gravity: float = GRAVITY):
        self.gravity = gravity

    def step(
        self,
        state: "LanderState",
        action: np.ndarray,
        weather_force: tuple[float, float],
        weather_torque: float,
        ground_y: float,
        platform_rect: tuple[float, float, float, float],
    ) -> tuple["LanderState", bool, bool]:
        """One physics tick. Returns (new_state, crashed, landed)."""

        main_cmd  = float(np.clip(action[0],  0.0,  1.0))
        left_cmd  = float(np.clip(action[1], -1.0,  1.0))
        right_cmd = float(np.clip(action[2], -1.0,  1.0))

        # No fuel → no thrust
        if state.fuel <= 0:
            main_cmd = left_cmd = right_cmd = 0.0

        fuel_used = (
            main_cmd          * FUEL_MAIN
            + abs(left_cmd)   * FUEL_SIDE
            + abs(right_cmd)  * FUEL_SIDE
        )
        new_fuel = max(0.0, state.fuel - fuel_used)
        # use mid-step fuel mass for slightly better consistency
        mass = LANDER_MASS + 0.5 * (state.fuel + new_fuel)

        cos_a = math.cos(state.angle)
        sin_a = math.sin(state.angle)

        # ── main engine: thrust along +nose direction in world ────────────────
        # nose = ( sin θ, -cos θ )
        fx_thrust =  main_cmd * MAIN_THRUST * sin_a
        fy_thrust = -main_cmd * MAIN_THRUST * cos_a

        # ── side thrusters: act along the rocket's perp axis (right side) ─────
        # perp_right = ( cos θ, sin θ )
        # left_cmd > 0  → fires LEFT nozzle → pushes rocket to the +perp side
        # right_cmd > 0 → fires RIGHT nozzle → pushes rocket to the -perp side
        lateral = (left_cmd - right_cmd) * SIDE_THRUST
        fx_side = lateral * cos_a
        fy_side = lateral * sin_a

        # torque from differential side thrust (and from weather)
        lever         = LANDER_HEIGHT / 2.0
        torque_thrust = (left_cmd - right_cmd) * SIDE_THRUST * lever * 0.5

        # ── net force ─────────────────────────────────────────────────────────
        wx, wy = weather_force
        fx_total = fx_thrust + fx_side + wx
        fy_total = fy_thrust + fy_side + wy + mass * self.gravity

        ax = fx_total / mass
        ay = fy_total / mass

        # ── integrate ─────────────────────────────────────────────────────────
        new_vx = state.vx + ax * DT
        new_vy = state.vy + ay * DT
        new_x  = state.x  + new_vx * DT
        new_y  = state.y  + new_vy * DT

        ang_acc   = (torque_thrust + weather_torque) / self.INERTIA
        new_ang_v = state.ang_vel + ang_acc * DT
        new_angle = state.angle + new_ang_v * DT
        # wrap to [-π, π]
        new_angle = (new_angle + math.pi) % (2 * math.pi) - math.pi

        # ── new state ─────────────────────────────────────────────────────────
        ns = LanderState(new_x, new_y)
        ns.vx = new_vx; ns.vy = new_vy
        ns.angle = new_angle; ns.ang_vel = new_ang_v
        ns.fuel = new_fuel

        # ── leg-tip world Y (body offsets (±hw, +hh)) ─────────────────────────
        # body → world: y' = dx*sin + dy*cos
        hw = LANDER_WIDTH  / 2.0 + 6.0
        hh = LANDER_HEIGHT / 2.0
        ll_y = new_y + (-hw) * sin_a + hh * cos_a
        rl_y = new_y +   hw  * sin_a + hh * cos_a

        ns.left_contact  = ll_y >= ground_y
        ns.right_contact = rl_y >= ground_y

        # ── terminal evaluation ───────────────────────────────────────────────
        # lowest point of body (centre + hh in body-down direction)
        body_bottom_y = new_y + hh * cos_a    # cos_a≈1 when upright

        crashed = False
        landed  = False

        touching = (body_bottom_y >= ground_y
                    or ns.left_contact or ns.right_contact)

        if touching:
            speed     = math.hypot(new_vx, new_vy)
            abs_angle = abs(new_angle)
            px1, _, px2, _ = platform_rect
            on_platform = px1 <= new_x <= px2

            if (on_platform
                and ns.left_contact and ns.right_contact
                and speed < LAND_VEL_MAX
                and abs_angle < LAND_ANG_MAX):
                landed = True
            elif speed > CRASH_VEL or abs_angle > CRASH_ANG or not on_platform:
                crashed = True
            else:
                # slow, near-vertical, but on terrain (not platform) — still a crash
                crashed = True

        return ns, crashed, landed

    # ── geometry helpers (used by renderer) ──────────────────────────────────

    def lander_corners(self, state: "LanderState") -> list[tuple[float, float]]:
        cos_a = math.cos(state.angle)
        sin_a = math.sin(state.angle)
        hw = LANDER_WIDTH  / 2.0
        hh = LANDER_HEIGHT / 2.0
        offsets = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
        return [
            (state.x + dx * cos_a - dy * sin_a,
             state.y + dx * sin_a + dy * cos_a)
            for dx, dy in offsets
        ]

    def leg_positions(
        self, state: "LanderState"
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        cos_a = math.cos(state.angle)
        sin_a = math.sin(state.angle)
        hw = LANDER_WIDTH  / 2.0 + 6.0
        hh = LANDER_HEIGHT / 2.0
        lx = state.x + (-hw) * cos_a -  hh * sin_a
        ly = state.y + (-hw) * sin_a +  hh * cos_a
        rx = state.x +   hw  * cos_a -  hh * sin_a
        ry = state.y +   hw  * sin_a +  hh * cos_a
        return (lx, ly), (rx, ry)

    def nozzle_position(
        self, state: "LanderState"
    ) -> tuple[float, float]:
        """World-space position of the nozzle exit (lower body centre)."""
        cos_a = math.cos(state.angle)
        sin_a = math.sin(state.angle)
        hh = LANDER_HEIGHT / 2.0
        nx = state.x + 0.0 * cos_a - hh * sin_a
        ny = state.y + 0.0 * sin_a + hh * cos_a
        return nx, ny
