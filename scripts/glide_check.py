"""Check the blade force in MuJoCo against hand formulas and save a plot.

    python scripts/glide_check.py
"""

import os

import matplotlib

matplotlib.use("Agg")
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
    data.qpos[2] = -MASS * G / cfg.stiffness
    data.qvel[:2] = v0
    t, v = [], []
    for i in range(round(seconds / model.opt.timestep)):
        force.apply(data)
        mujoco.mj_step(model, data)
        t.append((i + 1) * model.opt.timestep)
        v.append(data.qvel[:2].copy())
    return np.array(t), np.array(v)


t, v = run((2.0, 0.5), 10.0)
hand = 2.0 - cfg.glide_friction * G * t
print(f"speed along the blade at 10 s: {v[-1, 0]:.3f} m/s   hand formula: {hand[-1]:.3f} m/s")
print(f"sideways speed at 0.05 s: {v[int(0.05 / 0.005) - 1, 1]:.4f} m/s   at 10 s: {v[-1, 1]:.4f} m/s")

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
out = os.path.expanduser("~/robotics/rl-lab/videos/ice_glide_check.png")
fig.savefig(out)
print("saved", out)
