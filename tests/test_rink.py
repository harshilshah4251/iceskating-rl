"""The rink loads, and nothing in it can touch the blade or the robot."""

import mujoco

from skatelab.sim import RinkCfg, rink_xml, sled_xml


def test_rink_loads():
    model = mujoco.MjModel.from_xml_string(rink_xml())
    assert model.ngeom > 0


def test_scenery_never_collides():
    model = mujoco.MjModel.from_xml_string(sled_xml())
    assert (model.geom_contype == 0).all()
    assert (model.geom_conaffinity == 0).all()


def test_trees_stay_outside_the_boards():
    cfg = RinkCfg()
    model = mujoco.MjModel.from_xml_string(rink_xml(cfg=cfg))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for g in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if name.startswith("trunk_"):
            x, y, _ = data.geom_xpos[g]
            assert abs(x) > cfg.length / 2 or abs(y) > cfg.width / 2


def test_same_seed_same_rink():
    assert rink_xml(cfg=RinkCfg(seed=3)) == rink_xml(cfg=RinkCfg(seed=3))
    assert rink_xml(cfg=RinkCfg(seed=3)) != rink_xml(cfg=RinkCfg(seed=4))
