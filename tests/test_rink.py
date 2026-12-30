"""The rink loads, nothing in it can touch the blade, and the scenery stays off the ice."""

import math

import mujoco
import pytest

from skatelab.sim import RinkCfg, rink_xml, sled_xml
from skatelab.sim.rink import outline


def forward(cfg):
    model = mujoco.MjModel.from_xml_string(rink_xml(cfg=cfg))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def names(model, prefix):
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.startswith(prefix):
            yield g


def test_rink_loads():
    model = mujoco.MjModel.from_xml_string(rink_xml())
    assert model.ngeom > 0


def test_scenery_never_collides():
    model = mujoco.MjModel.from_xml_string(sled_xml())
    assert (model.geom_contype == 0).all()
    assert (model.geom_conaffinity == 0).all()


def test_ice_tops_sit_at_zero():
    # The blade force puts the ice surface at z = 0; the picture must match within a millimetre.
    model, data = forward(RinkCfg())
    tops = []
    for g in names(model, "ice_"):
        half = model.geom_size[g][2] if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX else model.geom_size[g][1]
        tops.append(data.geom_xpos[g][2] + half)
    assert max(tops) == pytest.approx(0.0, abs=1e-9)
    assert min(tops) > -0.001


def test_boards_follow_the_rounded_outline():
    cfg = RinkCfg()
    hx, hy, r = cfg.length / 2, cfg.width / 2, cfg.corner_radius
    for x, y, _ in outline(cfg, 0.04, 0.4):
        dx, dy = max(abs(x) - (hx - r), 0), max(abs(y) - (hy - r), 0)
        assert math.hypot(dx, dy) == pytest.approx(r + 0.04, abs=1e-6)


def test_buildings_and_tree_stay_off_the_ice():
    cfg = RinkCfg()
    model, data = forward(cfg)
    for prefix in ("building_", "tree_", "ornament_"):
        for g in names(model, prefix):
            x, y, _ = data.geom_xpos[g]
            assert abs(x) > cfg.length / 2 + 0.5 or abs(y) > cfg.width / 2 + 0.5


def test_same_seed_same_rink():
    assert rink_xml(cfg=RinkCfg(seed=3)) == rink_xml(cfg=RinkCfg(seed=3))
    assert rink_xml(cfg=RinkCfg(seed=3)) != rink_xml(cfg=RinkCfg(seed=4))
