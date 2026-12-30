"""Train any task with PPO, optionally starting from an earlier run's policy.

    python scripts/train.py --task glide --init stand_v2 --steps 1500000 --run glide_v1

Same loop and words as train_stand.py (physics step, decision, try, round, piece, pass). The one new thing is --init:

    --init RUN   start from that run's policy and its input scaling, instead of a random network.
                 It works because stand, glide and push all use the same 51 inputs and 15 actions.
                 The earlier run's files are only read, never changed.
"""

import argparse
import json
import os
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from skatelab.tasks.mirror import MirrorRolloutBuffer, mirror_maps
from skatelab.tasks.skate import TASKS, make_task, run_settings

RUNS = Path(__file__).resolve().parent.parent / "runs"


def make_env(task: str, settings: dict, rank: int, seed: int):
    def _init():
        torch.set_num_threads(1)  # one core per duck process
        env = make_task(task, **settings)
        env.reset(seed=seed + rank)
        return env

    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--init", help="earlier run to start from, e.g. stand_v2")
    parser.add_argument("--envs", type=int, default=12, help="ducks at once, one process each (about 1 GB each)")
    parser.add_argument("--steps", type=int, default=1_500_000, help="total decisions to learn from")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hold-head", action="store_true", help="hold neck, head and mouth still; drive legs only")
    parser.add_argument("--own-heading", action="store_true", help="glide/push: forward and sideways along the duck's heading")
    parser.add_argument("--stroke", action="store_true", help="push: reward real strokes (lift, take turns, glide)")
    parser.add_argument("--mirror", action="store_true", help="also train on the left-right flipped copy of each decision")
    args = parser.parse_args()

    settings = {"hold_head": args.hold_head}
    if args.own_heading:
        settings["own_heading"] = True  # only glide and push have this setting
    if args.stroke:
        # Real-stroke rewards, and a higher target speed: two-foot pushing already reached 0.75 m/s, so with a
        # 0.6 m/s target a better stroke could not earn any more forward reward.
        settings["stroke"], settings["target_speed"] = True, 1.0
    if args.init and run_settings(args.init).get("hold_head", False) != args.hold_head:
        # A 10-motor policy cannot drive a 15-motor task, or the other way round: the network sizes differ.
        raise SystemExit(f"--init {args.init} was trained with hold_head={not args.hold_head}; match it")

    out = RUNS / args.run
    out.mkdir(parents=True, exist_ok=True)
    # Save which task version this run uses, so scoring later rebuilds exactly the same task.
    record = {"task": args.task, "init": args.init, "settings": settings, "training": {"mirror": args.mirror}}
    (out / "task.json").write_text(json.dumps(record, indent=1))
    buffer = {}
    if args.mirror:
        maps = mirror_maps(make_task(args.task, **settings))
        buffer = {"rollout_buffer_class": MirrorRolloutBuffer, "rollout_buffer_kwargs": {"mirror": maps}}
    venv = VecMonitor(SubprocVecEnv([make_env(args.task, settings, i, args.seed) for i in range(args.envs)]))

    if args.init:
        # Keep the earlier run's input scaling (its averages and spreads), and keep updating it on the new task.
        env = VecNormalize.load(str(RUNS / args.init / "vecnormalize.pkl"), venv)
        env.training, env.norm_reward = True, True
        model = PPO.load(RUNS / args.init / "model.zip", env=env, device="cpu", tensorboard_log=str(out / "tb"), **buffer)
        print(f"starting from {args.init}")
    else:
        env = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = PPO(
            "MlpPolicy", env, n_steps=256, batch_size=1024, n_epochs=5, learning_rate=3e-4, gamma=0.99,
            gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
            policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]}, "log_std_init": -1.0},
            seed=args.seed, tensorboard_log=str(out / "tb"), verbose=1, device="cpu", **buffer,
        )
    model.verbose = 1
    if args.mirror:
        model.rollout_buffer.vecnorm = env  # the flipped copies are re-scaled with the live input averages
        model.rollout_buffer.policy = model.policy  # and scored by the live policy
    checkpoints = CheckpointCallback(
        save_freq=max(500_000 // args.envs, 1), save_path=str(out / "checkpoints"), save_vecnormalize=True
    )
    # reset_num_timesteps=True: the decision count starts again at 0 for this run, even when starting from --init.
    model.learn(total_timesteps=args.steps, callback=checkpoints, reset_num_timesteps=True)
    model.save(out / "model")
    env.save(str(out / "vecnormalize.pkl"))
    env.close()  # stop the duck processes now, so their memory is freed at once
    print(f"saved {out / 'model.zip'} and {out / 'vecnormalize.pkl'}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
