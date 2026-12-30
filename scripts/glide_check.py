"""Check the blade force in MuJoCo against hand formulas and save a plot.

    python scripts/glide_check.py

What it checks:
    Glide: friction along the blade slows it at  mu x g = 0.01 x 9.81 = 0.098 m/s^2.
           Starting at 2 m/s, after 10 s the speed should be  2 - 0.098 x 10 = 1.019 m/s.
    Grip:  a sideways speed of 0.5 m/s should die out almost at once, because grip across the blade is strong.
"""

import os

import matplotlib

matplotlib.use("Agg")  # draw plots to files, with no screen
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from skatelab.physics import BladeContactCfg
from skatelab.sim import BladeForce, sled_xml

G, MASS = 9.81, 0.821
cfg = BladeContactCfg()


def run(v0, seconds):
    model = mujoco.MjModel.from_xml_string(sled_xml(mass=MASS))
    data = mujoco.MjData(model)
    force = BladeForce(model, ["blade"], cfg)
    # qpos is (x, y, z, yaw) for the sled. Start it at the depth where the ice spring holds its weight,
    # so the test starts settled: depth = weight / stiffness.
    data.qpos[2] = -MASS * G / cfg.stiffness
    data.qvel[:2] = v0  # start speed (forward, sideways)
    t, v = [], []
    for i in range(round(seconds / model.opt.timestep)):
        force.apply(data)
        mujoco.mj_step(model, data)
        t.append((i + 1) * model.opt.timestep)
        v.append(data.qvel[:2].copy())
    return np.array(t), np.array(v)


t, v = run((2.0, 0.5), 10.0)  # 2 m/s forward and 0.5 m/s sideways, for 10 s
hand = 2.0 - cfg.glide_friction * G * t  # the hand formula at every time
print(f"speed along the blade at 10 s: {v[-1, 0]:.3f} m/s   hand formula: {hand[-1]:.3f} m/s")
print(f"sideways speed at 0.05 s: {v[int(0.05 / 0.005) - 1, 1]:.4f} m/s   at 10 s: {v[-1, 1]:.4f} m/s")

# Left plot: MuJoCo against the hand formula. Right plot: the first 0.3 s of sideways speed.
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), dpi=80)
axes[0].plot(t, v[:, 0], label="MuJoCo")
axes[0].plot(t, hand, "--", label="hand formula")
axes[0].set(xlabel="time (s)", ylabel="speed along blade (m/s)", title="Glide")
axes[0].legend()
axes[1].plot(t[:60], v[:60, 1])
axes[1].set(xlabel="time (s)", ylabel="sideways speed (m/s)", title="Sideways speed dies")
for ax in axes:
    ax.grid(alpha=0.3)
fig.tight_layout()
out = os.path.join(os.environ.get("VIDEO_DIR", "videos"), "ice_glide_check.png")
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
fig.savefig(out)
print("saved", out)
