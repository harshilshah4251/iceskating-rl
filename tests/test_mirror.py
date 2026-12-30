"""The mirror map really flips the duck left to right, and flipping twice gives back the original."""

import mujoco
import numpy as np
import pytest

from skatelab.robots.microduck import MODEL
from skatelab.tasks.mirror import mirror_maps
from skatelab.tasks.skate import make_task

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="run scripts/fetch_microduck.py first")


@pytest.fixture(scope="module")
def env():
    return make_task("push", hold_head=True, own_heading=True, stroke=True)


def test_flipping_twice_gives_back_the_original(env):
    obs_perm, obs_sign, act_perm, act_sign = mirror_maps(env)
    x = np.random.default_rng(0).normal(size=len(obs_perm))
    assert np.allclose((x[obs_perm] * obs_sign)[obs_perm] * obs_sign, x)
    a = np.random.default_rng(1).normal(size=len(act_perm))
    assert np.allclose((a[act_perm] * act_sign)[act_perm] * act_sign, a)


def test_mirror_map_is_a_true_left_right_flip(env):
    # Bend the legs at random, then bend them the mirrored way. The left blade of one pose must sit exactly where
    # the right blade of the other sits, with y flipped. This checks the joint signs in the robot's mirror map.
    _, _, act_perm, act_sign = mirror_maps(env)
    m, d = env.model, env.data
    stand = env.skater.stand_qpos[env.qpos_ids]
    offset = np.random.default_rng(2).uniform(-0.3, 0.3, len(act_perm))
    blades = []
    for off in (offset, offset[act_perm] * act_sign):
        d.qpos[:] = env.skater.stand_qpos
        d.qpos[env.qpos_ids] = stand + off
        mujoco.mj_kinematics(m, d)
        blades.append([d.xpos[b].copy() for b in env.blade_ids])
    (left, right), (left_m, right_m) = blades
    flip = np.array([1.0, -1.0, 1.0])
    assert np.allclose(left * flip, right_m, atol=2e-3)
    assert np.allclose(right * flip, left_m, atol=2e-3)


def test_inputs_flip_like_the_duck(env):
    # Lean the trunk to the left: in the flipped copy it must lean to the right by the same amount.
    obs_perm, obs_sign, _, _ = mirror_maps(env)
    env.reset(seed=0)
    obs = env._obs()
    flipped = obs[obs_perm] * obs_sign
    assert flipped[1] == pytest.approx(-obs[1])  # sideways part of gravity
    assert flipped[4] == pytest.approx(obs[4])  # nodding spin stays
