"""Render still pictures of the empty rink from a few cameras, headless.

    python scripts/render_rink.py --out videos/rink

Use it to check the scene after changing skatelab/sim/rink.py, before rendering a whole video.
"""

import argparse
import os

# Draw pictures with the GPU but no screen ("EGL"). Must be set before mujoco is imported.
os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
import mujoco

from skatelab.sim import rink_xml

parser = argparse.ArgumentParser()
parser.add_argument("--out", default=os.path.join(os.environ.get("VIDEO_DIR", "videos"), "rink"))
args = parser.parse_args()
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

model = mujoco.MjModel.from_xml_string(rink_xml())
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)  # work out where everything is, without moving time forward
renderer = mujoco.Renderer(model, height=480, width=800)
renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1

# Each view: (distance [m], elevation [degrees, negative looks down], azimuth [degrees], point to look at).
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
