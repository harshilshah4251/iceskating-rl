"""Render the Microduck on blades on the rink, with blade marks, its head camera and labels. No policy yet:
the joints hold the standing pose.

    python scripts/render_skater.py --speed 1.0 --seconds 3 --out videos/duck_on_ice.mp4

The loop, once per physics step:
    1. BladeForce.apply  works out the ice force on each blade
    2. mj_step           moves the world forward one step (2 ms)
    3. every 1/30 s      draw a picture: main camera, head camera, blade marks and labels
"""

import argparse
import math
import os

# Draw pictures with the GPU but no screen ("EGL"). Must be set before mujoco is imported.
os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
import mujoco

from skatelab.robots import load_robot
from skatelab.sim import BladeForce, build_skater
from skatelab.sim.skater import CAMERA
from skatelab.sim.visuals import BladeMarks, compose

parser = argparse.ArgumentParser()
parser.add_argument("--robot", default="microduck")
parser.add_argument("--speed", type=float, default=1.0, help="start speed forward [m/s]")
parser.add_argument("--seconds", type=float, default=3.0)
parser.add_argument("--out", default=os.path.join(os.environ.get("VIDEO_DIR", "videos"), "duck_on_ice.mp4"))
parser.add_argument("--still", help="also save the frame at this time [s] as a PNG next to the video", type=float)
args = parser.parse_args()
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

# --- Build the world and put the duck in its standing pose ---
skater = build_skater(load_robot(args.robot))
m = skater.model  # the model: what the world IS (shapes, masses, joints). It does not change.
data = mujoco.MjData(m)  # the data: what the world is DOING right now (positions, speeds, forces)
data.qpos[:], data.ctrl[:] = skater.stand_qpos, skater.stand_ctrl  # joints at the stand pose; motors hold it
data.qvel[0] = args.speed  # qvel is every joint speed; index 0 is the trunk's forward (x) speed
force = BladeForce(m, skater.blades, skater.blade_cfg)
marks = BladeMarks(m, skater.blades)
trunk = m.body(skater.name(skater.robot.root_body)).id

# --- Two cameras: a big one that follows the duck, and the duck's own 64 x 48 head camera ---
main = mujoco.Renderer(m, height=576, width=1024)
head = mujoco.Renderer(m, height=48, width=64)
camera = mujoco.MjvCamera()
# distance: how far back [m]; elevation: degrees down (negative looks down); azimuth: which side, in degrees.
camera.distance, camera.elevation, camera.azimuth = 0.9, -16.0, 205.0

fps = 30
every = round(1 / (fps * m.opt.timestep))  # physics steps per video frame: 1 / (30 x 0.002) = about 17
frames, fell_at = [], None
for i in range(round(args.seconds / m.opt.timestep)):
    force.apply(data)
    mujoco.mj_step(m, data)
    # "Fell" means the trunk tipped more than 60 degrees. xmat[trunk][8] is how much the trunk's up arrow still
    # points up: 1 when upright, cos(60 degrees) = 0.5 at a 60 degree tilt.
    if fell_at is None and data.xmat[trunk][8] < math.cos(math.radians(60)):
        fell_at = data.time
    if i % every:
        continue  # not a video frame step: keep simulating, draw nothing
    marks.record(data)
    camera.lookat[:] = data.xpos[trunk]  # follow the duck...
    camera.lookat[2] = 0.08  # ...but keep looking at a fixed height, so the picture does not jump when it falls
    main.update_scene(data, camera)  # MuJoCo makes its list of shapes to draw
    main.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1  # turn on fog
    marks.draw(main.scene)  # add the blade marks to that list
    head.update_scene(data, skater.name(CAMERA))  # the head camera's view
    marks.draw(head.scene)
    speed = math.hypot(*data.qvel[:2])  # speed over the ice: sqrt(vx^2 + vy^2)
    status = f"t {data.time:.1f} s  speed {speed:.2f} m/s"
    status += "  fell" if fell_at else "  no policy yet"
    frames.append(
        compose(
            main.render(),
            inset=head.render(),
            inset_label="head camera, 64 x 48 px",
            corners={"top_left": "Ice skating · Microduck", "bottom_left": "Simulation, MuJoCo", "bottom_right": status},
        )
    )
    if args.still is not None and abs(data.time - args.still) < 0.5 / fps:
        imageio.imwrite(args.out.rsplit(".", 1)[0] + ".png", frames[-1])

# macro_block_size=1 keeps the exact picture size; video players usually want sizes in steps of 16.
imageio.mimsave(args.out, frames, fps=fps, macro_block_size=1)
print(f"saved {args.out}: {len(frames)} frames, fell at {fell_at if fell_at is None else round(fell_at, 2)} s, x = {data.qpos[0]:.2f} m")
