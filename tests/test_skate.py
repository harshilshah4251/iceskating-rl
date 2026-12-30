"""Glide and push follow the Gymnasium rules, start at the right speed, and score speed and one-blade glides."""

import math

import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from skatelab.robots.microduck import MODEL
from skatelab.tasks.skate import GlideEnv, PushEnv, make_task
from skatelab.tasks.stand import StandEnv

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="run scripts/fetch_microduck.py first")


@pytest.fixture(scope="module")
def glide():
    return GlideEnv()


@pytest.fixture(scope="module")
def push():
    return PushEnv()


def test_follow_the_gymnasium_rules(glide, push):
    check_env(glide, skip_render_check=True)
    check_env(push, skip_render_check=True)


def test_same_inputs_as_stand(glide, push):
    # Same 51 inputs, so each task can start from the policy trained on the one before.
    stand = StandEnv()
    assert glide.observation_space.shape == push.observation_space.shape == stand.observation_space.shape
    assert glide.action_space.shape == push.action_space.shape == stand.action_space.shape


def test_glide_starts_moving(glide):
    speeds = []
    for seed in range(10):
        glide.reset(seed=seed)
        speeds.append(glide.forward_speed())
    assert min(speeds) >= 0.5 and max(speeds) <= 1.5


def test_push_starts_almost_still(push):
    push.reset(seed=0)
    assert 0.0 <= push.forward_speed() <= 0.3


def test_forward_reward_follows_speed(push):
    push.reset(seed=0)
    push.data.qvel[0] = 0.3
    assert push._task_terms()["forward"] == pytest.approx(0.5)  # 0.3 / 0.6
    push.data.qvel[0] = -2.0
    assert push._task_terms()["forward"] == -1.0


def test_one_blade_glide_needs_load_and_speed(push):
    push.reset(seed=0)
    left, right = push.blade_ids
    push.data.xfrc_applied[left, 2], push.data.xfrc_applied[right, 2] = 7.0, 1.0  # left carries 87.5%
    push.data.qvel[0] = 0.5
    assert push.one_blade_glide()
    push.data.qvel[0] = 0.1  # too slow: standing on one foot is not a glide
    assert not push.one_blade_glide()
    push.data.qvel[0] = 0.5
    push.data.xfrc_applied[left, 2], push.data.xfrc_applied[right, 2] = 4.0, 4.0  # even weight
    assert not push.one_blade_glide()


def test_hold_head_drives_only_the_legs():
    env = make_task("push", hold_head=True)
    assert env.action_space.shape == (10,)
    assert env.observation_space.shape == (36,)  # 6 + 3 x 10
    assert not any(n in env.active_names for n in ("neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth"))
    env.reset(seed=0)
    env.step(np.ones(10))  # every active motor asks for its largest change
    held = [a for a in range(env.model.nu) if a not in env.active]
    assert np.allclose(env.data.ctrl[held], env.skater.stand_ctrl[held])  # the head targets did not move
    assert np.allclose(env.data.ctrl[env.active], env.skater.stand_ctrl[env.active] + env.cfg.action_scale)


def test_default_still_drives_all_fifteen_motors():
    env = make_task("push")
    assert env.action_space.shape == (15,) and env.observation_space.shape == (51,)


def test_own_heading_pays_for_gliding_where_it_faces():
    # A duck that has turned 55 degrees and glides straight ahead at 0.75 m/s.
    for own, forward, sideways in ((True, 0.75, 0.0), (False, 0.75 * math.cos(math.radians(55)), 0.75 * math.sin(math.radians(55)))):
        env = make_task("glide", own_heading=own)
        env.reset(seed=0)
        a = math.radians(55)
        env.data.qpos[3:7] = (math.cos(a / 2), 0.0, 0.0, math.sin(a / 2))  # trunk turned 55 degrees about up
        env.data.qvel[0:2] = (0.75 * math.cos(a), 0.75 * math.sin(a))
        mujoco.mj_forward(env.model, env.data)
        assert env.forward_speed() == pytest.approx(forward, abs=0.02)
        assert abs(env.sideways_speed()) == pytest.approx(sideways, abs=0.02)


def _set_loads(env, left, right):
    env.data.xfrc_applied[env.blade_ids[0], 2], env.data.xfrc_applied[env.blade_ids[1], 2] = left, right


def test_stroke_real_glide_needs_a_lifted_foot():
    env = make_task("push", stroke=True)
    env.reset(seed=0)
    env.data.qvel[0] = 0.5
    _set_loads(env, 8.0, 0.0)  # right foot lifted
    assert env.real_glide()
    _set_loads(env, 7.0, 1.0)  # 87% on the left, but the right still touches: not a real glide
    assert not env.real_glide()


def test_stroke_lift_time_pays_for_long_lifts_that_take_turns():
    env = make_task("push", stroke=True)
    env.reset(seed=0)
    dt = env.cfg.control_dt

    def lift(foot, decisions):
        paid = 0.0
        for _ in range(decisions):
            _set_loads(env, *((0.0, 8.0) if foot == 0 else (8.0, 0.0)))
            paid += env._stroke_terms()["lift_time"]
        _set_loads(env, 4.0, 4.0)  # touch down
        return paid + env._stroke_terms()["lift_time"]

    assert lift(0, 30) == pytest.approx(30 * dt - 0.2)  # left up 0.6 s: earns 0.4
    assert lift(1, 30) == pytest.approx(30 * dt - 0.2)  # right next: takes turns, earns again
    assert lift(1, 30) == 0.0  # right again: same foot twice, earns nothing
    assert lift(0, 5) == pytest.approx(5 * dt - 0.2)  # a 0.1 s flick costs a little


def test_stroke_glide_pays_only_when_the_feet_take_turns():
    env = make_task("push", stroke=True)
    env.reset(seed=0)
    env.data.qvel[0] = 0.5
    env.data.xpos[env.blade_ids[0]][2] = 0.02  # the left blade is 2 cm up when lifted

    def lifted_left_terms():
        _set_loads(env, 0.0, 8.0)  # left up, gliding on the right
        return env._stroke_terms()

    first = lifted_left_terms()  # first lift ever: counts as taking turns
    assert first["real_glide"] == 1.0
    _set_loads(env, 4.0, 4.0)
    env._stroke_terms()  # left back down
    again = lifted_left_terms()  # left again: a scooter push
    assert again["real_glide"] == 0.0 and again["clearance"] == 0.0


def test_stroke_hop_is_fined():
    env = make_task("push", stroke=True)
    env.reset(seed=0)
    _set_loads(env, 0.0, 0.0)
    terms = env._stroke_terms()
    assert terms["hop"] == 1.0 and terms["real_glide"] == 0.0


def test_stand_reward_is_unchanged():
    env = StandEnv()
    env.reset(seed=0)
    _, reward, _, _, info = env.step(np.zeros(env.action_space.shape))
    assert set(info["terms"]) == {"alive", "upright", "pose", "action_rate", "wobble", "fall"}
    assert reward == pytest.approx(sum(StandEnv.WEIGHTS[k] * v for k, v in info["terms"].items()))
