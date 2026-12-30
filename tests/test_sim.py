"""The MuJoCo scene gives the same answers as the hand formulas."""

import mujoco
import pytest
from scenes import G, MASS

from skatelab.physics import BladeContactCfg
from skatelab.sim import BladeForce, sled_xml


def run(v0, seconds, yaw=0.0):
    model = mujoco.MjModel.from_xml_string(sled_xml())
    data = mujoco.MjData(model)
    force = BladeForce(model, ["blade"], BladeContactCfg())
    data.qpos[2] = -MASS * G / BladeContactCfg().stiffness
    data.qpos[3] = yaw
    data.qvel[:2] = v0
    for _ in range(round(seconds / model.opt.timestep)):
        force.apply(data)
        mujoco.mj_step(model, data)
    return data


def test_glide_slows_at_mu_g():
    data = run((2.0, 0.0), 10.0)
    assert data.qvel[0] == pytest.approx(2.0 - 0.01 * G * 10.0, abs=0.03)


def test_sideways_speed_dies():
    data = run((2.0, 0.5), 1.0)
    assert abs(data.qvel[1]) < 0.02


def test_sideways_speed_is_gone_in_a_few_steps():
    data = run((2.0, 0.5), 0.05)
    assert abs(data.qvel[1]) < 0.01


def test_energy_never_grows():
    data = run((2.0, 0.5), 10.0)
    assert (data.qvel[:2] ** 2).sum() < 2.0**2 + 0.5**2


def test_unknown_body_is_refused():
    model = mujoco.MjModel.from_xml_string(sled_xml())
    with pytest.raises(ValueError):
        BladeForce(model, ["nope"])
