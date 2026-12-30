"""Render still pictures of the empty rink from a few cameras, headless.

    python scripts/render_rink.py --out ~/robotics/rl-lab/videos/rink
"""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
import mujoco

from skatelab.sim import rink_xml

parser = argparse.ArgumentParser()
parser.add_argument("--out", default=os.path.expanduser("~/robotics/rl-lab/videos/rink"))
args = parser.parse_args()

model = mujoco.MjModel.from_xml_string(rink_xml())
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
renderer = mujoco.Renderer(model, height=480, width=800)
renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1

views = {"wide": (19.0, -24.0, 125.0, (0, 0, 1)), "low": (4.0, -6.0, 20.0, (2.0, 0.5, 0.4))}
for name, (distance, elevation, azimuth, lookat) in views.items():
    camera = mujoco.MjvCamera()
    camera.distance, camera.elevation, camera.azimuth = distance, elevation, azimuth
    camera.lookat[:] = lookat
    renderer.update_scene(data, camera)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
    path = f"{args.out}_{name}.png"
    imageio.imwrite(path, renderer.render())
    print("saved", path)
