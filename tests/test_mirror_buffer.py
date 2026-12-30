"""The mirror buffer gives PPO each flipped decision with the policy's own chance for it."""

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.policies import ActorCriticPolicy

from skatelab.tasks.mirror import MirrorRolloutBuffer

STEPS, DUCKS = 4, 2
# Two inputs and two actions that swap left and right; the second input also flips sign.
MIRROR = (np.array([1, 0]), np.array([1.0, -1.0]), np.array([1, 0]), np.array([1.0, 1.0]))


class NoScaling:
    def normalize_obs(self, x):
        return x

    def unnormalize_obs(self, x):
        return x


def filled_buffer():
    box = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
    policy = ActorCriticPolicy(box, box, lambda _: 3e-4)
    buf = MirrorRolloutBuffer(STEPS, box, box, n_envs=DUCKS, mirror=MIRROR)
    buf.vecnorm, buf.policy = NoScaling(), policy
    rng = np.random.default_rng(0)
    for _ in range(STEPS):
        obs = rng.uniform(-1, 1, (DUCKS, 2)).astype(np.float32)
        act = rng.uniform(-1, 1, (DUCKS, 2)).astype(np.float32)
        with torch.no_grad():
            values, log_probs, _ = policy.evaluate_actions(torch.as_tensor(obs), torch.as_tensor(act))
        buf.add(obs, act, np.ones(DUCKS), np.zeros(DUCKS), values, log_probs)
    buf.compute_returns_and_advantage(torch.zeros(DUCKS), np.zeros(DUCKS))
    return buf, policy


def test_flipped_half_holds_flipped_decisions_with_their_own_chance():
    buf, policy = filled_buffer()
    batch = next(buf.get())
    real, flipped = slice(0, STEPS * DUCKS), slice(STEPS * DUCKS, None)
    assert len(buf.observations) == 2 * STEPS * DUCKS
    assert np.allclose(buf.observations[flipped], buf.observations[real][:, [1, 0]] * [1.0, -1.0])
    assert np.allclose(buf.actions[flipped], buf.actions[real][:, [1, 0]])
    with torch.no_grad():
        _, now, _ = policy.evaluate_actions(batch.observations, batch.actions)
    # Before PPO changes the policy, every decision, real or flipped, has a chance ratio of exactly 1.
    assert torch.allclose(now, batch.old_log_prob, atol=1e-5)
    assert np.allclose(buf.advantages[flipped], buf.advantages[real])
    assert np.allclose(buf.returns[flipped], buf.returns[real])
