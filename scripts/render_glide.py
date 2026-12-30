"""Render the blade gliding on ice to an MP4, headless.

    python scripts/render_glide.py --out ~/robotics/rl-lab/videos/ice_blade_glide.mp4
"""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
import mujoco

from skatelab.physics import BladeContactCfg
from skatelab.sim import BladeForce, sled_xml

parser = argparse.ArgumentParser()
parser.add_argument("--out", default=os.path.expanduser("~/robotics/rl-lab/videos/ice_blade_glide.mp4"))
parser.add_argument("--seconds", type=float, default=4.0)
args = parser.parse_args()

cfg = BladeContactCfg()
model = mujoco.MjModel.from_xml_string(sled_xml())
data = mujoco.MjData(model)
force = BladeForce(model, ["blade"], cfg)
data.qpos[2] = -cfg.damping_mass * 9.81 / cfg.stiffness
data.qvel[:2] = (2.0, 0.5)

blade = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "blade")
renderer = mujoco.Renderer(model, height=448, width=800)
camera = mujoco.MjvCamera()
camera.distance, camera.elevation, camera.azimuth = 2.0, -18.0, 200.0
frames, every = [], round(1 / (30 * model.opt.timestep))
for i in range(round(args.seconds / model.opt.timestep)):
    force.apply(data)
    mujoco.mj_step(model, data)
    if i % every == 0:
        camera.lookat[:] = data.xpos[blade]  # Follow the blade.
        renderer.update_scene(data, camera)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
        frames.append(renderer.render())
imageio.mimsave(args.out, frames, fps=30)
print(f"saved {args.out}: {len(frames)} frames, x = {data.qpos[0]:.2f} m, y = {data.qpos[1]:.3f} m")
