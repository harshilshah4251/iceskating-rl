"""Score a trained policy on any task and make a video. Like play_stand.py, plus speed and glide numbers.

    python scripts/play.py --task push --run push_v1 --tries 20

Each try is 10 s on fixed seeds the policy never trained on (1000, 1001, ...), for three controllers:
    nothing      motors hold the standing angles
    ankle rule   the hand-made balance rule: ankle target = stand + 2 x forward lean
    policy       the trained network
Numbers reported per controller: tries that stayed up, time up, distance forward, speed over the last 5 s, and the
share of moving time spent gliding on one blade (push only).
"""

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from play_stand import ankle_rule, load_policy  # noqa: E402  (same helpers as the stand scorer)

from skatelab.sim.skater import CAMERA  # noqa: E402
from skatelab.sim.visuals import BladeMarks, compose  # noqa: E402
from skatelab.tasks.skate import TASKS, PushEnv, make_task, run_settings  # noqa: E402


def run_try(env, act, seed, frames=None, title=""):
    obs, _ = env.reset(seed=seed)
    total, glide_steps, moving_steps, late_speeds, path, lift_steps = 0.0, 0, 0, [], 0.0, 0
    r0 = env.data.xmat[env.trunk].reshape(3, 3)
    heading0 = math.atan2(r0[1, 0], r0[0, 0])
    if frames is not None:
        marks = BladeMarks(env.model, env.skater.blades)
        main = mujoco.Renderer(env.model, height=576, width=1024)
        head = mujoco.Renderer(env.model, height=48, width=64)
        camera = mujoco.MjvCamera()
        camera.distance, camera.elevation, camera.azimuth = 1.0, -16.0, 205.0
    fell = False
    lifts, was_up = [], np.zeros(2, dtype=bool)  # which foot each lift-off was: 0 left, 1 right
    air_steps = 0  # decisions with one foot off the ice
    lap = getattr(env.cfg, "lap_radius", 0) > 0
    stop_mode = getattr(env.cfg, "stop_after", (0, 0))[1] > 0
    stop_t0 = stop_v0 = stopped_at = None  # when the stop command came, the speed then, and when speed fell below 0.1
    angle0, swept, off = math.atan2(env.data.qpos[1], env.data.qpos[0]), 0.0, []
    for step in range(env.max_steps):
        obs, reward, fell, truncated, _ = env.step(act(obs))
        total += reward
        speed = math.hypot(env.data.qvel[0], env.data.qvel[1])  # speed over the ice, in any direction
        path += speed * env.cfg.control_dt  # distance actually travelled, curves included
        if env.data.time > env.cfg.episode_s / 2:
            late_speeds.append(speed)
        if isinstance(env, PushEnv):
            up = env.lifted()
            skating = not (stop_mode and env.stopping())  # the stroke beat counts only while told to skate
            for i in np.flatnonzero(up & ~was_up & skating):  # a lift-off: this foot just left the ice
                lifts.append(int(i))
            was_up = up
            air_steps += int(up.sum() == 1)
        if stop_mode and env.stopping():
            if stop_t0 is None:
                stop_t0, stop_v0 = env.data.time, speed
            if stopped_at is None and speed < 0.1:
                stopped_at = env.data.time
        if lap:  # angle swept around the rink centre, counter-clockwise positive
            a = math.atan2(env.data.qpos[1], env.data.qpos[0])
            swept += math.remainder(a - angle0, 2 * math.pi)
            angle0 = a
            off.append(abs(env.lap_error()[1]))
        if isinstance(env, PushEnv) and speed > 0.2:
            moving_steps += 1
            glide_steps += env.one_blade_glide()
            lift_steps += int(env.lifted().sum() == 1)  # one foot really off the ice
        if frames is not None and step % 2 == 0:
            marks.record(env.data)
            camera.lookat[:] = env.data.xpos[env.trunk]
            camera.lookat[2] = 0.08
            main.update_scene(env.data, camera)
            main.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
            marks.draw(main.scene)
            head.update_scene(env.data, env.skater.name(CAMERA))
            status = f"t {env.data.time:.1f} s  speed {speed:.2f} m/s  tilt {math.degrees(env.tilt()):.0f} deg"
            frames.append(compose(main.render(), inset=head.render(), inset_label="head camera, 64 x 48 px",
                                  corners={"top_left": title, "bottom_left": "Simulation, MuJoCo",
                                           "bottom_right": status + ("  fell" if fell else "")}))
        if fell or truncated:
            break
    r1 = env.data.xmat[env.trunk].reshape(3, 3)
    turned = math.degrees(math.remainder(math.atan2(r1[1, 0], r1[0, 0]) - heading0, 2 * math.pi))
    return {
        "time": env.data.time, "fell": fell, "reward": total, "distance": path, "turned": abs(turned),
        "late_speed": float(np.mean(late_speeds)) if late_speeds else 0.0,
        "glide_share": glide_steps / moving_steps if moving_steps else 0.0,
        "lift_share": lift_steps / moving_steps if moving_steps else 0.0,
        "left_lifts": lifts.count(0), "right_lifts": lifts.count(1),
        # Mean time a foot stays up per lift-off [s]: how long each one-leg glide lasts.
        "glide_time": air_steps * env.cfg.control_dt / len(lifts) if lifts else 0.0,
        "laps": swept / (2 * math.pi), "off_track": float(np.mean(off)) if off else 0.0,
        "stop_v0": stop_v0 or 0.0, "end_speed": math.hypot(env.data.qvel[0], env.data.qvel[1]),
        "stop_time": (stopped_at - stop_t0) if stopped_at is not None else math.inf,
        "stopped": stopped_at is not None and not fell,
        # Share of lift-offs made by the other foot than the lift before: 100% is left, right, left, ...
        "alternate": float(np.mean(np.diff(lifts) != 0)) if len(lifts) > 1 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--tries", type=int, default=20)
    parser.add_argument("--video", help="default: videos/duck_<task>_policy.mp4")
    args = parser.parse_args()
    video = args.video or os.path.join(os.environ.get("VIDEO_DIR", "videos"), f"duck_{args.task}_policy.mp4")

    env = make_task(args.task, **run_settings(args.run))  # the same task version the run was trained on
    controllers = {"nothing": lambda _o: np.zeros(env.action_space.shape), "ankle rule": ankle_rule(env), "policy": load_policy(args.run, env)}
    print(f"task {args.task}, run {args.run}: {args.tries} tries of {env.cfg.episode_s:.0f} s with pushes, seeds 1000+")
    print("distance = path actually travelled; turned = heading change from start to end of the try")
    print("one-blade = one blade carries 75%+ of the weight; foot lifted = one blade fully off the ice (share of moving time)")
    print(f"{'controller':11s} {'stayed up':>10s} {'time up':>8s} {'distance':>9s} {'late speed':>11s} {'turned':>7s} "
          f"{'one-blade':>10s} {'foot lifted':>12s} {'reward':>8s}")
    for name, act in controllers.items():
        r = [run_try(env, act, 1000 + k) for k in range(args.tries)]
        up = sum(not x["fell"] for x in r)
        mean = lambda key: float(np.mean([x[key] for x in r]))  # noqa: E731
        print(f"{name:11s} {up:>4d} / {args.tries:<3d} {mean('time'):>6.2f} s {mean('distance'):>7.2f} m "
              f"{mean('late_speed'):>8.2f} m/s {mean('turned'):>5.0f}° {100 * mean('glide_share'):>8.0f} % "
              f"{100 * mean('lift_share'):>10.0f} % {mean('reward'):>8.1f}")
        if isinstance(env, PushEnv):
            left, right = sum(x["left_lifts"] for x in r), sum(x["right_lifts"] for x in r)
            print(f"{'':11s} lifts left {left}, right {right}; next lift on the other foot {100 * mean('alternate'):.0f} %;"
                  f" one-leg glide {mean('glide_time'):.2f} s per lift")
            if getattr(env.cfg, "stop_after", (0, 0))[1] > 0:
                done = [x for x in r if x["stopped"]]
                t = f"{np.mean([x['stop_time'] for x in done]):.2f} s" if done else "-"
                print(f"{'':11s} stopped below 0.1 m/s and stayed up: {len(done)} / {len(r)}; time to stop {t}; "
                      f"speed at stop command {mean('stop_v0'):.2f} m/s; end speed {mean('end_speed'):.2f} m/s")
            if getattr(env.cfg, "lap_radius", 0) > 0:
                print(f"{'':11s} laps {mean('laps'):.2f} (min {min(x['laps'] for x in r):.2f}); "
                      f"off the lap circle {mean('off_track'):.2f} m on average")

    frames = []
    r = run_try(env, controllers["policy"], 1000, frames, title=f"{args.task.capitalize()} task · trained policy")
    os.makedirs(os.path.dirname(video) or ".", exist_ok=True)
    imageio.mimsave(video, frames, fps=25, macro_block_size=1)
    imageio.imwrite(video.rsplit(".", 1)[0] + ".png", frames[len(frames) // 2])
    print(f"saved {video}: try 1000, {'fell' if r['fell'] else 'stayed up'}, {r['distance']:.2f} m in {r['time']:.1f} s")


if __name__ == "__main__":
    main()
