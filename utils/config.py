"""Central hyperparameter configuration for the Atmospheric Lander project."""

import os

# ── Render / Screen ──────────────────────────────────────────────────────────
FPS           = 60
SCREEN_W      = 900
SCREEN_H      = 650
HUD_LEFT_W    = 185          # left HUD panel width (pixels)
HUD_RIGHT_W   = 170          # right HUD panel width
HUD_BOTTOM_H  = 60           # bottom HUD panel height

# ── Environment / World ──────────────────────────────────────────────────────
# World coordinates ARE screen coordinates — keeps rendering simple.
WORLD_WIDTH   = SCREEN_W
WORLD_HEIGHT  = SCREEN_H

DT            = 1 / 60       # physics timestep (seconds)
MAX_STEPS     = 1000

# ── Physics / Lander ─────────────────────────────────────────────────────────
GRAVITY_EARTH = 9.8          # m/s²
GRAVITY_MARS  = 3.72
GRAVITY       = GRAVITY_EARTH

LANDER_MASS   = 1000.0       # kg (dry)
FUEL_MASS     = 500.0        # kg initial
MAIN_THRUST   = 22000.0      # N max  (TWR ≈ 1.5 fully loaded → can hover & climb)
SIDE_THRUST   = 4000.0       # N max per side (rotational + lateral nudge)
FUEL_MAIN     = 0.25         # kg/step main engine
FUEL_SIDE     = 0.08         # kg/step per side thruster

# Lander dimensions (pixels) — must match the rendered sprite scale.
LANDER_WIDTH  = 40           # body width
LANDER_HEIGHT = 80           # nose-to-nozzle length

# Velocity / angle clip & landing thresholds
MAX_VEL       = 25.0         # m/s clip for obs normalisation
MAX_ANG_VEL   = 5.0          # rad/s
LAND_VEL_MAX  = 2.5          # m/s combined speed for soft landing
LAND_ANG_MAX  = 0.18         # rad ≈ 10° — must be near vertical
CRASH_VEL     = 6.0          # m/s above this on impact → crash
CRASH_ANG     = 0.50         # rad ≈ 28° — too tilted on impact → crash

# ── Aerodynamics / Weather force scaling ─────────────────────────────────────
# Wind is given in m/s but force is derived via a coefficient so it actually
# matters relative to the lander mass (drag formula gives negligible force).
WIND_FORCE_COEF  = 90.0      # N per (m/s) of wind  → wind=10 m/s ≈ 0.6 m/s² accel
WIND_TORQUE_COEF = 5500.0    # Nm per unit turbulence (random sign) — visible tilt

WIND_X_MAX    = 18.0
WIND_Y_MAX    = 8.0

# ── Observation / Action ─────────────────────────────────────────────────────
OBS_DIM       = 12
ACT_DIM       = 3

# ── PPO Hyperparameters ──────────────────────────────────────────────────────
LEARNING_RATE  = 3e-4
GAMMA          = 0.99
GAE_LAMBDA     = 0.95
PPO_EPSILON    = 0.2
VALUE_COEF     = 0.5
ENTROPY_COEF   = 0.01
MAX_GRAD_NORM  = 0.5
N_STEPS        = 2048
BATCH_SIZE     = 64
N_EPOCHS       = 10
N_ENVS         = 4

# ── Network Architecture ─────────────────────────────────────────────────────
HIDDEN_SIZE    = 256
HEAD_SIZE      = 128
LOG_STD_INIT   = -0.5
LOG_STD_MIN    = -4.0
LOG_STD_MAX    = 0.5

# ── Training paths ───────────────────────────────────────────────────────────
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TOTAL_TIMESTEPS  = 3_000_000
CHECKPOINT_EVERY = 25         # episodes
CURRICULUM_CHECK = 50
LOG_DIR          = os.path.join(_ROOT, "logs")
MODEL_DIR        = os.path.join(_ROOT, "models")

# Visual training: render every Nth physics step (1 = every step, 60 fps cap).
# Higher values speed up learning while still showing motion.
VISUAL_RENDER_EVERY = 1

# ── Reward shaping ───────────────────────────────────────────────────────────
# Terminal rewards
R_SUCCESS       = 200.0
R_CRASH         = -100.0
R_OUT_OF_BOUNDS = -80.0
R_FUEL_EMPTY    = -40.0
R_SOFT_BONUS    = 60.0       # bonus for low-velocity touchdown
R_CENTER_BONUS  = 30.0       # bonus for landing near platform centre
R_WEATHER_BONUS = 25.0       # bonus per weather difficulty stage

# Per-step shaping  (kept gentle so terminal rewards dominate)
R_APPROACH_COEF = 0.02       # potential-based progress reward
R_VEL_COEF      = -0.0008    # quadratic penalty on speed (gentle)
R_ANG_COEF      = -0.05      # penalty on tilt
R_FUEL_COEF     = -0.0015    # penalty for using thrusters
R_ALIVE_COEF    = -0.02      # tiny per-step alive cost (encourages landing)
