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
import pickle
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from skatelab.tasks.mirror import MirrorRolloutBuffer, mirror_maps
from skatelab.tasks.skate import TASKS, make_task, run_settings

RUNS = Path(__file__).resolve().parent.parent / "runs"


class HealthGuard(BaseCallback):
    """Stop a run early when PPO's own numbers show it is broken, instead of finding out an hour later.

    approx_kl is how far one round's update moved the policy; a healthy run stays near 0.01-0.05. clip_fraction is the
    share of samples PPO had to cut off. Both far too high for 3 rounds in a row means the update itself is wrong.
    """

    def __init__(self, max_kl=1.0, max_clip=0.7, rounds=3):
        super().__init__()
        self.max_kl, self.max_clip, self.rounds, self.bad, self.stopped = max_kl, max_clip, rounds, 0, ""

    def _on_rollout_start(self):
        values = self.model.logger.name_to_value  # the last update's numbers, as printed in the log
        kl, clip = values.get("train/approx_kl", 0.0), values.get("train/clip_fraction", 0.0)
        broken = not np.isfinite(kl) or kl > self.max_kl or clip > self.max_clip
        self.bad = self.bad + 1 if broken else 0
        if self.bad >= self.rounds:
            self.stopped = f"approx_kl {kl:.3g}, clip_fraction {clip:.2f} for {self.rounds} rounds"

    def _on_step(self):
        return not self.stopped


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
    parser.add_argument("--gait-period", type=float, default=0.0, help="push: stroke clock, one left+right cycle [s]")
    parser.add_argument("--one-side", action="store_true", help="push with clock: learn one side, mirror it to the other")
    parser.add_argument("--lift-window", type=float, default=0.5, help="push with clock: share of a half beat foot is up")
    parser.add_argument("--target-speed", type=float, help="push with clock: speed for full forward pay (default 1.0)")
    parser.add_argument("--still-weight", type=float, default=4.0, help="stop mode: pay for being still")
    parser.add_argument("--stop-after", type=float, nargs=2, help="push with clock: stop command time range [s]")
    parser.add_argument("--lap-radius", type=float, default=0.0, help="push with clock: skate laps of this circle [m]")
    parser.add_argument("--episode-s", type=float, help="length of one try [s] (default 10)")
    parser.add_argument("--edge-weight", type=float, default=0.0, help="push with clock: fine on blade roll past 20 deg")
    parser.add_argument("--holder-height", type=float, help="gap between sole and blade edge [m], e.g. 0.02")
    parser.add_argument("--heading-weight", type=float, default=1.0, help="push with clock: fine on heading drift")
    parser.add_argument("--thrust-weight", type=float, default=0.0, help="push with clock: pay for forward ice push")
    parser.add_argument("--stroke-min-speed", type=float, default=0.0, help="push with clock: speed for full stroke pay")
    parser.add_argument("--action-filter", type=float, default=0.0, help="push with clock: share of last action kept")
    parser.add_argument("--smooth-weight", type=float, default=0.05, help="push with clock: fine on jerky actions")
    parser.add_argument("--forward-weight", type=float, default=2.0, help="push with clock: weight of forward speed")
    parser.add_argument("--start-speed", type=float, nargs=2, help="forward speed range at the start of a try [m/s]")
    parser.add_argument("--lr", type=float, help="learning rate (default 3e-4, or the --init run's)")
    parser.add_argument("--reset-std", type=float, help="set the action spread to this, so the policy explores again")
    args = parser.parse_args()

    settings = {"hold_head": args.hold_head}
    if args.own_heading:
        settings["own_heading"] = True  # only glide and push have this setting
    if args.stroke:
        # Real-stroke rewards, and a higher target speed: two-foot pushing already reached 0.75 m/s, so with a
        # 0.6 m/s target a better stroke could not earn any more forward reward.
        settings["stroke"], settings["target_speed"] = True, 1.0
    if args.gait_period:
        settings["gait_period"], settings["target_speed"] = args.gait_period, 1.0
        settings["forward_weight"] = args.forward_weight
        if args.target_speed:
            settings["target_speed"] = args.target_speed
        if args.one_side:
            settings["one_side"] = True
        settings["lift_window"], settings["smooth_weight"] = args.lift_window, args.smooth_weight
        settings["action_filter"] = args.action_filter
        settings["stroke_min_speed"] = args.stroke_min_speed
        settings["thrust_weight"] = args.thrust_weight
        settings["heading_weight"] = args.heading_weight
        settings["edge_weight"] = args.edge_weight
        if args.lap_radius:
            settings["lap_radius"] = args.lap_radius
        if args.stop_after:
            settings["stop_after"] = tuple(args.stop_after)
            settings["still_weight"] = args.still_weight
    if args.episode_s:
        settings["episode_s"] = args.episode_s
    if args.holder_height:
        settings["holder_height"] = args.holder_height
    if args.start_speed:
        settings["start_speed"] = tuple(args.start_speed)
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

    def fresh_model(env):
        return PPO(
            "MlpPolicy", env, n_steps=256, batch_size=1024, n_epochs=5, learning_rate=3e-4, gamma=0.99,
            gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
            policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]}, "log_std_init": -1.0},
            seed=args.seed, tensorboard_log=str(out / "tb"), verbose=1, device="cpu", **buffer,
        )

    if args.init:
        with open(RUNS / args.init / "vecnormalize.pkl", "rb") as f:
            old_norm = pickle.load(f)
        extra = venv.observation_space.shape[0] - old_norm.obs_rms.mean.shape[0]
        if extra == 0:
            # Keep the earlier run's input scaling (its averages and spreads), and keep updating it on the new task.
            env = VecNormalize.load(str(RUNS / args.init / "vecnormalize.pkl"), venv)
            env.training, env.norm_reward = True, True
            model = PPO.load(RUNS / args.init / "model.zip", env=env, device="cpu", tensorboard_log=str(out / "tb"), **buffer)
        else:
            # The new task has extra inputs at the end (the stroke clock). Copy the old network and give the new
            # inputs zero weights, so the duck starts out acting exactly as before and learns to use them.
            env = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
            env.obs_rms.mean = np.concatenate([old_norm.obs_rms.mean, np.zeros(extra)])
            env.obs_rms.var = np.concatenate([old_norm.obs_rms.var, np.full(extra, 0.5)])  # sin and cos spread
            env.obs_rms.count, env.ret_rms = old_norm.obs_rms.count, old_norm.ret_rms
            model = fresh_model(env)
            state = model.policy.state_dict()
            for name, old in PPO.load(RUNS / args.init / "model.zip", device="cpu").policy.state_dict().items():
                if old.shape == state[name].shape:
                    state[name] = old
                else:  # a first layer: one column per input
                    state[name] = torch.cat([old, torch.zeros(old.shape[0], extra)], dim=1)
            model.policy.load_state_dict(state)
        print(f"starting from {args.init}")
    else:
        env = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = fresh_model(env)
    model.verbose = 1
    if args.lr:  # smaller steps for fine-tuning; a loaded model keeps its old rate otherwise
        model.learning_rate = args.lr
        model._setup_lr_schedule()
    if args.reset_std:
        with torch.no_grad():
            model.policy.log_std.fill_(float(np.log(args.reset_std)))
    if args.mirror:
        model.rollout_buffer.vecnorm = env  # the flipped copies are re-scaled with the live input averages
        model.rollout_buffer.policy = model.policy  # and scored by the live policy
    guard = HealthGuard()
    checkpoints = CheckpointCallback(
        save_freq=max(500_000 // args.envs, 1), save_path=str(out / "checkpoints"), save_vecnormalize=True
    )
    # reset_num_timesteps=True: the decision count starts again at 0 for this run, even when starting from --init.
    model.learn(total_timesteps=args.steps, callback=[checkpoints, guard], reset_num_timesteps=True)
    model.save(out / "model")
    env.save(str(out / "vecnormalize.pkl"))
    if guard.stopped:  # saved anyway, so a false alarm does not lose the run
        raise SystemExit(f"stopped early: {guard.stopped}")
    env.close()  # stop the duck processes now, so their memory is freed at once
    print(f"saved {out / 'model.zip'} and {out / 'vecnormalize.pkl'}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
