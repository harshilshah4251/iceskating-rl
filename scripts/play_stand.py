"""Score a trained stand policy and make a video of it.

    python scripts/play_stand.py --run stand_v1 --tries 20 --video videos/duck_stand_policy.mp4

Scoring: each "try" is one 10 s episode, with pushes, on fixed seeds the policy never trained on (1000, 1001, ...).
We compare three controllers on the same tries:
    nothing       motors hold the standing angles (what we had before training)
    ankle rule    the hand-made rule: ankle target = stand + 2 x forward lean
    policy        the trained neural network
"""

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
import mujoco
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from skatelab.sim.skater import CAMERA
from skatelab.sim.visuals import BladeMarks, compose
from skatelab.tasks.stand import StandEnv

RUNS = Path(__file__).resolve().parent.parent / "runs"


def load_policy(run: str, env: StandEnv):
    # The policy was trained on SCALED observations, so we must scale them the same way, with the saved averages.
    norm = VecNormalize.load(str(RUNS / run / "vecnormalize.pkl"), DummyVecEnv([lambda: env]))
    norm.training = False  # do not update the averages while testing
    model = PPO.load(RUNS / run / "model.zip", device="cpu")
    return lambda obs: model.predict(norm.normalize_obs(obs), deterministic=True)[0]


def ankle_rule(env: StandEnv):
    # The baseline from our earlier test, written as an action. Action units are scaled by action_scale.
    names = env.active_names  # the motors the policy drives, in action order
    left, right = names.index("left_ankle"), names.index("right_ankle")

    def act(_obs):
        up = env.data.xmat[env.trunk].reshape(3, 3)[:, 2]
        lean = math.atan2(-up[0], up[2])  # forward lean [rad]
        a = np.zeros(len(names))
        a[left], a[right] = -2.0 * lean / env.cfg.action_scale, 2.0 * lean / env.cfg.action_scale
        return a

    return act


def run_try(env: StandEnv, act, seed: int, frames=None):
    obs, _ = env.reset(seed=seed)
    total, marks = 0.0, None
    if frames is not None:
        marks = BladeMarks(env.model, env.skater.blades)
        main = mujoco.Renderer(env.model, height=576, width=1024)
        head = mujoco.Renderer(env.model, height=48, width=64)
        camera = mujoco.MjvCamera()
        camera.distance, camera.elevation, camera.azimuth = 0.9, -16.0, 205.0
    for step in range(env.max_steps):
        obs, reward, fell, truncated, _ = env.step(act(obs))
        total += reward
        if frames is not None and step % 2 == 0:  # 50 decisions a second -> draw every 2nd for a 25 fps video
            marks.record(env.data)
            camera.lookat[:] = env.data.xpos[env.trunk]
            camera.lookat[2] = 0.08
            main.update_scene(env.data, camera)
            main.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
            marks.draw(main.scene)
            head.update_scene(env.data, env.skater.name(CAMERA))
            status = f"t {env.data.time:.1f} s  tilt {math.degrees(env.tilt()):.0f} deg"
            frames.append(compose(main.render(), inset=head.render(), inset_label="head camera, 64 x 48 px",
                                  corners={"top_left": "Stand task · trained policy", "bottom_left": "Simulation, MuJoCo",
                                           "bottom_right": status + ("  fell" if fell else "")}))
        if fell or truncated:
            return env.data.time, fell, total
    return env.data.time, False, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="stand_v1")
    parser.add_argument("--tries", type=int, default=20)
    parser.add_argument("--video", default=os.path.join(os.environ.get("VIDEO_DIR", "videos"), "duck_stand_policy.mp4"))
    args = parser.parse_args()

    env = StandEnv()
    controllers = {"nothing": lambda _o: np.zeros(env.action_space.shape), "ankle rule": ankle_rule(env), "policy": load_policy(args.run, env)}
    print(f"{args.tries} tries of {env.cfg.episode_s:.0f} s with pushes, seeds 1000+")
    print(f"{'controller':12s} {'stood 10 s':>11s} {'mean time up':>13s} {'mean reward':>12s}")
    for name, act in controllers.items():
        results = [run_try(env, act, 1000 + k) for k in range(args.tries)]
        stood = sum(not fell for _, fell, _ in results)
        print(f"{name:12s} {stood:>5d} / {args.tries:<3d} {np.mean([t for t, _, _ in results]):>11.2f} s {np.mean([r for *_, r in results]):>12.1f}")

    frames = []
    seconds, fell, _ = run_try(env, controllers["policy"], 1000, frames)
    os.makedirs(os.path.dirname(args.video) or ".", exist_ok=True)
    imageio.mimsave(args.video, frames, fps=25, macro_block_size=1)
    imageio.imwrite(args.video.rsplit(".", 1)[0] + ".png", frames[len(frames) // 2])
    print(f"saved {args.video}: try 1000, {'fell' if fell else 'stood'} at {seconds:.1f} s")


if __name__ == "__main__":
    main()
