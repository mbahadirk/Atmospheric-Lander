"""Gymnasium-compatible Atmospheric Lander environment."""

import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from env.physics  import PhysicsEngine, LanderState
from env.weather  import WeatherSystem, WeatherMode
from env.terrain  import Terrain
from utils.config import (
    ACT_DIM, MAX_STEPS,
    WORLD_WIDTH, WORLD_HEIGHT,
    MAX_VEL, MAX_ANG_VEL, FUEL_MASS,
    WIND_X_MAX, WIND_Y_MAX,
    HUD_LEFT_W, HUD_RIGHT_W, HUD_BOTTOM_H,
    R_SUCCESS, R_CRASH, R_OUT_OF_BOUNDS, R_FUEL_EMPTY,
    R_SOFT_BONUS, R_CENTER_BONUS, R_WEATHER_BONUS,
    R_APPROACH_COEF, R_VEL_COEF, R_ANG_COEF, R_FUEL_COEF, R_ALIVE_COEF,
    LAND_VEL_MAX,
)


class LanderEnv(gym.Env):
    """2-D atmospheric lander.

    Observation (12,):
        [x_n, y_n, vx, vy, angle, ang_vel,
         left_contact, right_contact, fuel_n,
         wind_x, wind_y, turbulence]

    Action (3,):
        [main_thrust ∈ [0, 1],  left ∈ [-1, 1],  right ∈ [-1, 1]]
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        render_mode:     str | None = None,
        weather_weights: list[float] | None = None,
        platform_width:  int   = 200,
        gravity:         float | None = None,
        seed:            int | None = None,
    ):
        super().__init__()
        self.render_mode    = render_mode
        self.weather_weights = weather_weights or [1.0, 0.0, 0.0, 0.0]
        self.platform_width = platform_width

        obs_low  = np.array([-1, 0, -MAX_VEL, -MAX_VEL, -math.pi, -MAX_ANG_VEL,
                              0, 0, 0, -WIND_X_MAX, -WIND_Y_MAX, 0],
                            dtype=np.float32)
        obs_high = np.array([ 1, 1,  MAX_VEL,  MAX_VEL,  math.pi,  MAX_ANG_VEL,
                              1, 1, 1,  WIND_X_MAX,  WIND_Y_MAX, 1],
                            dtype=np.float32)
        self.observation_space = spaces.Box(obs_low, obs_high, dtype=np.float32)
        self.action_space = spaces.Box(
            low  = np.array([0.0, -1.0, -1.0], dtype=np.float32),
            high = np.array([1.0,  1.0,  1.0], dtype=np.float32),
        )

        grav = gravity if gravity is not None else 9.8
        self.physics = PhysicsEngine(gravity=grav)
        self.weather = WeatherSystem(seed=seed)
        self.terrain = Terrain(platform_width=platform_width, seed=seed)

        self.state: LanderState | None = None
        self._step_count   = 0
        self._prev_phi     = 0.0
        self._weather_mode = 0
        self._success      = False
        self._crashed      = False
        self._last_action  = np.zeros(ACT_DIM, dtype=np.float32)

        self._renderer = None

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        modes = [WeatherMode.CALM, WeatherMode.WINDY,
                 WeatherMode.STORMY, WeatherMode.HURRICANE]
        w = self._norm_weights(self.weather_weights)
        self._weather_mode = int(self.np_random.choice(modes, p=w))
        self.weather.reset(mode=self._weather_mode)
        self.terrain.reset(platform_width=self.platform_width)

        sx, sy = self.terrain.spawn_position()
        self.state = LanderState(sx, sy)
        self.state.vx    = float(self.np_random.uniform(-1.5, 1.5))
        self.state.vy    = float(self.np_random.uniform(0.0, 2.0))
        self.state.angle = float(self.np_random.uniform(-0.15, 0.15))

        self._step_count  = 0
        self._success     = False
        self._crashed     = False
        self._prev_phi    = -self._dist_to_target()
        self._last_action = np.zeros(ACT_DIM, dtype=np.float32)

        return self._obs(), self._info()

    def step(self, action: np.ndarray):
        assert self.state is not None
        self._last_action = np.asarray(action, dtype=np.float32).copy()
        self._step_count += 1

        wx, wy, _turb, raw_torque = self.weather.step()
        force  = self.weather.compute_force(wx, wy)
        torque = self.weather.compute_torque(raw_torque)

        new_state, crashed, landed = self.physics.step(
            self.state, action,
            weather_force  = force,
            weather_torque = torque,
            ground_y       = self.terrain.ground_y,
            platform_rect  = self.terrain.platform_rect,
        )
        self.state = new_state

        out_of_bounds = (
            new_state.x < 0 or new_state.x > WORLD_WIDTH
            or new_state.y < -WORLD_HEIGHT * 0.5
        )
        fuel_empty = (new_state.fuel <= 0
                      and new_state.y < self.terrain.ground_y - 50
                      and not (crashed or landed))

        terminated = crashed or landed or out_of_bounds or fuel_empty
        truncated  = (not terminated) and (self._step_count >= MAX_STEPS)

        if crashed:
            self._crashed = True
        if landed:
            self._success = True

        reward = self._reward(crashed, landed, out_of_bounds, fuel_empty, action)
        info   = self._info()
        info["success"] = landed
        info["crashed"] = crashed

        if self.render_mode == "human":
            self.render()

        return self._obs(), reward, terminated, truncated, info

    def render(self):
        from env.renderer import GameRenderer
        if self._renderer is None:
            self._renderer = GameRenderer()
        return self._renderer.render(
            state    = self.state,
            terrain  = self.terrain,
            weather  = self.weather,
            action   = self._last_action,
            hud_data = {},
        )

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ── internals ─────────────────────────────────────────────────────────────

    def _norm_weights(self, w):
        a = np.array(w, dtype=np.float64)
        return a / a.sum()

    def _dist_to_target(self) -> float:
        return math.hypot(
            self.state.x - self.terrain.platform_x,
            self.state.y - self.terrain.platform_y,
        )

    def _obs(self) -> np.ndarray:
        s = self.state
        # x_n is 0 at left HUD edge, 1 at right HUD edge — agent sees the
        # *visible* world, not abstract world coordinates.
        visible_w = max(1.0, WORLD_WIDTH - HUD_LEFT_W - HUD_RIGHT_W)
        visible_h = max(1.0, WORLD_HEIGHT - HUD_BOTTOM_H)
        x_n = (s.x - HUD_LEFT_W) / visible_w * 2.0 - 1.0
        y_n = 1.0 - s.y / visible_h
        return np.array([
            float(np.clip(x_n, -1.5, 1.5)),
            float(np.clip(y_n, -0.5, 1.5)),
            float(np.clip(s.vx, -MAX_VEL, MAX_VEL)) / MAX_VEL,
            float(np.clip(s.vy, -MAX_VEL, MAX_VEL)) / MAX_VEL,
            s.angle / math.pi,
            float(np.clip(s.ang_vel, -MAX_ANG_VEL, MAX_ANG_VEL)) / MAX_ANG_VEL,
            float(s.left_contact),
            float(s.right_contact),
            s.fuel / FUEL_MASS,
            self.weather.wind_x / WIND_X_MAX,
            self.weather.wind_y / WIND_Y_MAX,
            self.weather.turbulence,
        ], dtype=np.float32)

    def _info(self) -> dict:
        return {
            "step":         self._step_count,
            "weather_mode": self._weather_mode,
            "fuel":         self.state.fuel if self.state else 0.0,
            "success":      self._success,
            "crashed":      self._crashed,
        }

    def _reward(self, crashed, landed, out_of_bounds, fuel_empty, action) -> float:
        s = self.state

        # potential-based progress: reward getting closer to platform
        phi_cur     = -self._dist_to_target()
        r_approach  = R_APPROACH_COEF * (phi_cur - self._prev_phi)
        self._prev_phi = phi_cur

        speed_sq = s.vx * s.vx + s.vy * s.vy
        r_vel    = R_VEL_COEF  * speed_sq
        r_ang    = R_ANG_COEF  * abs(s.angle)
        r_fuel   = R_FUEL_COEF * (
            float(action[0]) + 0.5 * (abs(float(action[1])) + abs(float(action[2])))
        )
        r_alive  = R_ALIVE_COEF

        r_term = 0.0
        if landed:
            speed    = math.sqrt(speed_sq)
            dist     = self._dist_to_target()
            max_dist = math.hypot(WORLD_WIDTH, WORLD_HEIGHT)
            r_term  = R_SUCCESS
            r_term += R_SOFT_BONUS   * max(0.0, 1.0 - speed / LAND_VEL_MAX)
            r_term += R_CENTER_BONUS * max(0.0, 1.0 - dist  / max_dist)
            if self._weather_mode >= 2:
                r_term += R_WEATHER_BONUS * self._weather_mode
        elif crashed:
            r_term = R_CRASH
        elif out_of_bounds:
            r_term = R_OUT_OF_BOUNDS
        elif fuel_empty:
            r_term = R_FUEL_EMPTY

        return r_approach + r_vel + r_ang + r_fuel + r_alive + r_term
