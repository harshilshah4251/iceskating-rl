"""Render the Microduck on blades on the rink, with blade marks, its head camera and labels. No policy yet:
the joints hold the standing pose.

    python scripts/render_skater.py --speed 1.0 --seconds 3 --out ~/robotics/rl-lab/videos/duck_on_ice.mp4
"""

import argparse
import math
import os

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
parser.add_argument("--out", default=os.path.expanduser("~/robotics/rl-lab/videos/duck_on_ice.mp4"))
parser.add_argument("--still", help="also save the frame at this time [s] as a PNG next to the video", type=float)
args = parser.parse_args()

skater = build_skater(load_robot(args.robot))
m = skater.model
data = mujoco.MjData(m)
data.qpos[:], data.ctrl[:] = skater.stand_qpos, skater.stand_ctrl
data.qvel[0] = args.speed
force = BladeForce(m, skater.blades, skater.blade_cfg)
marks = BladeMarks(m, skater.blades)
trunk = m.body(skater.name(skater.robot.root_body)).id

main = mujoco.Renderer(m, height=576, width=1024)
head = mujoco.Renderer(m, height=48, width=64)
camera = mujoco.MjvCamera()
camera.distance, camera.elevation, camera.azimuth = 0.9, -16.0, 205.0

fps = 30
every = round(1 / (fps * m.opt.timestep))
frames, fell_at = [], None
for i in range(round(args.seconds / m.opt.timestep)):
    force.apply(data)
    mujoco.mj_step(m, data)
    if fell_at is None and data.xmat[trunk][8] < math.cos(math.radians(60)):
        fell_at = data.time
    if i % every:
        continue
    marks.record(data)
    camera.lookat[:] = data.xpos[trunk]
    camera.lookat[2] = 0.08
    main.update_scene(data, camera)
    main.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
    marks.draw(main.scene)
    head.update_scene(data, skater.name(CAMERA))
    marks.draw(head.scene)
    speed = math.hypot(*data.qvel[:2])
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

imageio.mimsave(args.out, frames, fps=fps, macro_block_size=1)
print(f"saved {args.out}: {len(frames)} frames, fell at {fell_at if fell_at is None else round(fell_at, 2)} s, x = {data.qpos[0]:.2f} m")
