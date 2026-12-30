"""Train the stand task with PPO (Stable-Baselines3) on CPU.

    python scripts/train_stand.py --envs 12 --steps 1500000 --run stand_v1

Words used here, from smallest to biggest:
    physics step  MuJoCo moves the world 2 ms
    decision      the policy picks one action: 20 ms = 10 physics steps. "--steps" counts decisions.
    try           one episode: up to 500 decisions (10 s), or until the duck falls
    round         12 ducks x 256 decisions = 3072 decisions collected, then one learning update
    piece         a shuffled slice of 1024 decisions from a round (3 pieces per round)
    pass          studying every piece once; each round does 5 passes = 15 small network updates

How training works, in one loop:
    1. Run 12 ducks at once, each in its own process, for 256 decisions each: one round, 3072 decisions.
    2. PPO looks at which actions led to more reward than expected, and nudges the policy toward them.
    3. Repeat until --steps decisions have been collected.

Outputs, under runs/<run>/:
    model.zip            the trained policy (a neural network)
    vecnormalize.pkl     the running averages used to scale observations; needed to replay the policy
    checkpoints/         saved policies along the way
    tb/                  TensorBoard logs: `tensorboard --logdir runs` to see reward curves
"""

import argparse
import os
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from skatelab.tasks.stand import StandEnv


def make_env(rank: int, seed: int):
    def _init():
        torch.set_num_threads(1)  # each duck process uses one core; many small torch calls get slower with more
        env = StandEnv()
        env.reset(seed=seed + rank)
        return env

    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", type=int, default=12, help="ducks simulated at once, one process each (about 1 GB of memory each)")
    parser.add_argument("--steps", type=int, default=3_000_000, help="total decisions to learn from")
    parser.add_argument("--run", default="stand_v1")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out = Path(__file__).resolve().parent.parent / "runs" / args.run
    out.mkdir(parents=True, exist_ok=True)

    env = SubprocVecEnv([make_env(i, args.seed) for i in range(args.envs)])
    env = VecMonitor(env)  # records each try's total reward and length, for the logs
    # VecNormalize keeps running averages of the observations and rewards and scales them to about size 1.
    # Neural networks learn much better from inputs of similar size.
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)

    model = PPO(
        "MlpPolicy",
        env,
        n_steps=256,  # decisions per duck per round: 256 x 12 = 3072 decisions per round
        batch_size=1024,  # a round's 3072 decisions are cut into 3 pieces of 1024...
        n_epochs=5,  # ...and every piece is studied in each of 5 passes
        learning_rate=3e-4,  # how big each nudge to the network is
        gamma=0.99,  # how much future reward counts: 0.99 looks about 100 decisions (2 s) ahead
        gae_lambda=0.95,
        clip_range=0.2,  # PPO's safety rule: never change the policy too much in one update
        ent_coef=0.0,
        # Two networks of two layers of 256 numbers: the actor picks actions, the critic guesses future reward.
        # log_std_init=-1 starts the random exploration small (std 0.37 of the action range).
        policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]}, "log_std_init": -1.0},
        seed=args.seed,
        tensorboard_log=str(out / "tb"),
        verbose=1,
    )
    # save_vecnormalize: a checkpoint is useless without the scaling averages it was trained with.
    checkpoints = CheckpointCallback(
        save_freq=max(500_000 // args.envs, 1), save_path=str(out / "checkpoints"), save_vecnormalize=True
    )
    model.learn(total_timesteps=args.steps, callback=checkpoints)
    model.save(out / "model")
    env.save(str(out / "vecnormalize.pkl"))
    env.close()  # stop the 12 duck processes now, so their memory (about 1 GB each) is freed at once
    print(f"saved {out / 'model.zip'} and {out / 'vecnormalize.pkl'}")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
