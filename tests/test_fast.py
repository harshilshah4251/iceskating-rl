"""The fast NumPy blade force gives the same answers as the PyTorch reference."""

import math

import mujoco
import numpy as np
import pytest
import torch

from skatelab.physics import BladeContact, BladeContactCfg
from skatelab.physics.fast import FastBladeContact
from skatelab.robots import load_robot
from skatelab.robots.microduck import MODEL
from skatelab.sim import BladeForce, build_skater


def random_rotation(g):
    # Random turn about up, then a small tilt: blades are never far from level on the ice.
    yaw, roll, pitch = g.uniform(-math.pi, math.pi), g.uniform(-0.5, 0.5), g.uniform(-0.2, 0.2)
    cz, sz, cx, sx, cy, sy = math.cos(yaw), math.sin(yaw), math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    return rz @ rx @ ry


@pytest.mark.parametrize("cfg", [BladeContactCfg(), BladeContactCfg(length=0.08, slip_speed=0.15)])
def test_matches_the_pytorch_reference(cfg):
    g = np.random.default_rng(0)
    b = 200  # 200 random blade states, some in the air, some sunk, moving and spinning
    pos = np.c_[g.uniform(-1, 1, (b, 2)), g.uniform(-0.006, 0.004, b)]
    rot = np.stack([random_rotation(g) for _ in range(b)])
    lin, ang = g.uniform(-2, 2, (b, 3)), g.uniform(-3, 3, (b, 3))
    ref = pos + g.uniform(-0.02, 0.02, (b, 3))
    ref_f, ref_t, _ = BladeContact(cfg, dtype=torch.float64)(*(torch.from_numpy(x) for x in (pos, rot, lin, ang, ref)))
    fast_f, fast_t = FastBladeContact(cfg)(pos, rot, lin, ang, ref)
    assert np.allclose(fast_f, ref_f.numpy(), atol=1e-10)
    assert np.allclose(fast_t, ref_t.numpy(), atol=1e-10)


@pytest.mark.skipif(not MODEL.exists(), reason="run scripts/fetch_microduck.py first")
def test_same_duck_motion_with_either_force():
    # One second of the standing duck with each force: the trunk must end in the same place.
    ends = []
    for fast in (False, True):
        skater = build_skater(load_robot("microduck"))
        m, d = skater.model, mujoco.MjData(skater.model)
        d.qpos[:], d.ctrl[:] = skater.stand_qpos, skater.stand_ctrl
        d.qvel[0] = 0.5
        force = BladeForce(m, skater.blades, skater.blade_cfg, fast=fast)
        for _ in range(int(0.5 / m.opt.timestep)):
            force.apply(d)
            mujoco.mj_step(m, d)
        ends.append(d.qpos[:7].copy())
    assert np.allclose(ends[0], ends[1], atol=1e-6)
