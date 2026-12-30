"""The stand task follows the Gymnasium rules, repeats with the same seed, and ends when the duck falls."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from skatelab.robots.microduck import MODEL
from skatelab.tasks.stand import StandCfg, StandEnv

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="run scripts/fetch_microduck.py first")


@pytest.fixture(scope="module")
def env():
    return StandEnv()


def test_follows_the_gymnasium_rules(env):
    check_env(env, skip_render_check=True)


def test_same_seed_same_start(env):
    a, _ = env.reset(seed=7)
    b, _ = env.reset(seed=7)
    c, _ = env.reset(seed=8)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_starts_upright_with_full_reward(env):
    env.reset(seed=0)
    _, reward, fell, truncated, info = env.step(np.zeros(env.action_space.shape))
    assert not fell and not truncated
    assert info["terms"]["upright"] > 0.95
    assert reward > 2.0


def test_doing_nothing_falls_within_two_seconds(env):
    env.reset(seed=0)
    for step in range(100):  # 100 decisions x 20 ms = 2 s
        _, reward, fell, _, info = env.step(np.zeros(env.action_space.shape))
        if fell:
            break
    assert fell
    assert info["terms"]["fall"] == 1.0
    assert reward < -40


def test_runs_out_of_time_at_ten_seconds():
    env = StandEnv(StandCfg(episode_s=0.1))
    env.reset(seed=0)
    truncated = False
    for _ in range(5):
        _, _, _, truncated, _ = env.step(np.zeros(env.action_space.shape))
    assert truncated
