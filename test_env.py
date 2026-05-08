"""Quick env sanity test — run from project root: python test_env.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env.lander_env import LanderEnv
import numpy as np

env = LanderEnv()
obs, info = env.reset()
print(f"spawn   x={env.state.x:.1f}  y={env.state.y:.1f}")
print(f"ground_y = {env.terrain.ground_y}")
print(f"platform = {[round(v,1) for v in env.terrain.platform_rect]}")
print()

# fire main engine — y should decrease (rocket going UP in screen space)
for i in range(20):
    action = np.array([0.9, 0.0, 0.0])
    obs, reward, term, trunc, info = env.step(action)
    print(f"step {i+1:2d}: y={env.state.y:.1f}  vy={env.state.vy:+.2f}  "
          f"fuel={env.state.fuel:.0f}  rew={reward:.3f}")
    if term or trunc:
        print("episode ended:", info)
        break

print("\nENV OK")
