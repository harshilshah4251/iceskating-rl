"""Mirror training: teach the policy the left-right flipped copy of every decision it lives through.

The duck and the rink are symmetric. If an action is good in some situation, its mirror image is good in the mirror
situation. So each round PPO studies the real decisions plus their flipped copies: twice the examples for free, and
a skill learned on one foot is learned on the other.

How a decision is flipped (input layout from StandEnv._obs: gravity 3, spin 3, joint angles n, speeds n, last action n):
    gravity seen from the trunk  (x, y, z) -> (x, -y, z)     left and right swap, so the sideways part flips
    trunk spin                   (x, y, z) -> (-x, y, -z)    roll and turn flip; nodding forward stays the same
    each joint and action        left <-> right, times the sign in the robot's mirror map (legs: -1)
The reward is kept: the task is symmetric, so the flipped decision earns the same.

This follows the "symmetric data augmentation" of SkiLab's training library (RSL-RL). The flipped copy gets its own
old action chance from the policy, because a one-footed policy gives the flipped action a very different chance.
"""

from __future__ import annotations

import numpy as np
import torch
from stable_baselines3.common.buffers import RolloutBuffer


def mirror_maps(env) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(obs_perm, obs_sign, act_perm, act_sign)``: flipped[i] = original[perm[i]] * sign[i]."""
    names, mirror = env.active_names, env.skater.robot.mirror
    act_perm = np.array([names.index(mirror[n][0]) for n in names])
    act_sign = np.array([mirror[n][1] for n in names], dtype=np.float64)
    n = len(names)
    obs_perm = [0, 1, 2, 3, 4, 5]
    obs_sign = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
    for block in range(3):  # joint angles, joint speeds, last action
        obs_perm += list(6 + block * n + act_perm)
        obs_sign += list(act_sign)
    if getattr(env.cfg, "gait_period", 0) > 0:
        # Stroke clock (sin, cos): the mirror of a left glide is a right glide, half a cycle on, so both flip sign.
        obs_perm += [6 + 3 * n, 7 + 3 * n]
        obs_sign += [-1.0, -1.0]
        if getattr(env.cfg, "lap_radius", 0) > 0:
            # Steer input (sin, cos of heading error): a left turn in the mirror is a right turn, so sin flips.
            obs_perm += [8 + 3 * n, 9 + 3 * n]
            obs_sign += [-1.0, 1.0]
        if getattr(env.cfg, "stop_after", (0, 0))[1] > 0:  # skate/stop command: the same in the mirror
            obs_perm += [len(obs_perm)]
            obs_sign += [1.0]
    return np.array(obs_perm), np.array(obs_sign), act_perm, act_sign


class MirrorRolloutBuffer(RolloutBuffer):
    """PPO's store of one round's decisions, plus a flipped copy of each, made just before PPO studies them."""

    def __init__(self, *args, mirror=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.mirror = mirror  # (obs_perm, obs_sign, act_perm, act_sign) from mirror_maps
        self.vecnorm = None  # set by the training script: the VecNormalize that scales the inputs
        self.policy = None  # set by the training script: the policy, to score the flipped actions

    def get(self, batch_size=None):
        assert self.full, "the round is not finished"
        if not self.generator_ready:
            names = ["observations", "actions", "values", "log_probs", "advantages", "returns"]
            for name in names:
                self.__dict__[name] = self.swap_and_flatten(self.__dict__[name])  # (steps, ducks, ...) -> (steps x ducks, ...)
            obs_perm, obs_sign, act_perm, act_sign = self.mirror
            # Stored inputs are already scaled by VecNormalize. Flip the real values, then scale again, because the
            # averages of left and right inputs are not exactly equal.
            raw = self.vecnorm.unnormalize_obs(self.observations)
            flipped_obs = self.vecnorm.normalize_obs(raw[:, obs_perm] * obs_sign).astype(self.observations.dtype)
            flipped_act = (self.actions[:, act_perm] * act_sign).astype(self.actions.dtype)
            # PPO compares each action's chance now with its chance when the round was played. The flipped action was
            # never played, so its "then" chance is the policy's chance for it now, before PPO changes anything.
            with torch.no_grad():
                _, flipped_log_probs, _ = self.policy.evaluate_actions(
                    torch.as_tensor(flipped_obs, device=self.device), torch.as_tensor(flipped_act, device=self.device)
                )
            self.log_probs = np.concatenate([self.log_probs, flipped_log_probs.cpu().numpy().reshape(self.log_probs.shape)])
            self.observations = np.concatenate([self.observations, flipped_obs])
            self.actions = np.concatenate([self.actions, flipped_act])
            for name in ["values", "advantages", "returns"]:  # the task is symmetric, so these are the same for the copy
                self.__dict__[name] = np.concatenate([self.__dict__[name]] * 2)
            self.generator_ready = True
        total = len(self.observations)
        indices = np.random.permutation(total)
        batch_size = batch_size or total
        for start in range(0, total, batch_size):
            yield self._get_samples(indices[start : start + batch_size])
