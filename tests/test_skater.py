"""The Microduck on blades: blades under the soles, level, pointing forward, and carrying the weight."""

import math

import mujoco
import numpy as np
import pytest

from skatelab.robots import load_robot
from skatelab.robots.microduck import MODEL
from skatelab.sim import BladeForce, build_skater
from skatelab.sim.skater import CAMERA

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="run scripts/fetch_microduck.py first")

SINK = 0.002


@pytest.fixture(scope="module")
def standing():
    skater = build_skater(load_robot("microduck"), sink=SINK)
    data = mujoco.MjData(skater.model)
    data.qpos[:] = skater.stand_qpos
    mujoco.mj_forward(skater.model, data)
    return skater, data


def test_module_is_valid():
    load_robot("microduck").validate()


def test_blade_edges_sit_at_the_sink_depth(standing):
    skater, data = standing
    for blade in skater.blades:
        assert data.xpos[skater.model.body(blade).id][2] == pytest.approx(-SINK, abs=0.0005)


def test_blades_are_level_and_point_forward(standing):
    skater, data = standing
    for blade in skater.blades:
        r = data.xmat[skater.model.body(blade).id].reshape(3, 3)
        assert math.degrees(math.acos(r[2, 2])) < 1.0
        assert math.degrees(math.acos(r[0, 0])) < 2.0


def test_blades_are_mirror_images(standing):
    skater, data = standing
    left, right = (data.xpos[skater.model.body(b).id] for b in skater.blades)
    assert left[1] > 0.03 and right[1] < -0.03
    assert left[1] == pytest.approx(-right[1], abs=0.001)
    assert left[0] == pytest.approx(right[0], abs=0.002)


def test_soles_sit_a_holder_height_above_the_edges(standing):
    skater, data = standing
    m = skater.model
    for side in ("left", "right"):
        g = m.geom(skater.name(f"{side}_foot_collision")).id
        mesh = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
        z = (m.mesh_vert[a : a + n] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])[:, 2].min()
        assert z + SINK == pytest.approx(skater.robot.holder_height, abs=0.002)


def test_blades_carry_the_weight():
    skater = build_skater(load_robot("microduck"), sink=SINK)
    m, data = skater.model, mujoco.MjData(skater.model)
    data.qpos[:], data.ctrl[:] = skater.stand_qpos, skater.stand_ctrl
    force = BladeForce(m, skater.blades, skater.blade_cfg)
    loads = []
    for i in range(int(0.3 / m.opt.timestep)):
        force.apply(data)
        mujoco.mj_step(m, data)
        if i * m.opt.timestep >= 0.1:
            loads.append(sum(data.xfrc_applied[m.body(b).id, 2] for b in skater.blades))
    assert np.mean(loads) == pytest.approx(m.body_mass.sum() * 9.81, rel=0.02)


def test_grip_does_not_chatter_on_the_feet():
    # Chatter = the sideways force flipping direction on most physics steps. It was ~90% before the fix.
    skater = build_skater(load_robot("microduck"), sink=SINK)
    m, data = skater.model, mujoco.MjData(skater.model)
    data.qpos[:], data.ctrl[:] = skater.stand_qpos, skater.stand_ctrl
    force = BladeForce(m, skater.blades, skater.blade_cfg)
    ids = [m.body(b).id for b in skater.blades]
    flips, prev, steps = [0, 0], [0.0, 0.0], int(0.3 / m.opt.timestep)
    for _ in range(steps):
        force.apply(data)
        mujoco.mj_step(m, data)
        for j, i in enumerate(ids):
            fy = data.xfrc_applied[i, 1]
            flips[j] += fy * prev[j] < 0
            prev[j] = fy
    assert max(flips) < 0.05 * steps


def test_head_camera_looks_forward_and_down(standing):
    skater, data = standing
    view = -data.cam_xmat[skater.model.camera(skater.name(CAMERA)).id].reshape(3, 3)[:, 2]
    assert view[0] > 0.8 and view[2] < -0.2
