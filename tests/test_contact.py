"""Known answers for the blade-ice force at the simulator's 5 ms step.

These check the code against its own equations, not against real ice.
"""

import pytest
from scenes import G, glide

from skatelab.physics import SURFACES, BladeContactCfg


def test_glide_slows_at_mu_g():
    r = glide(BladeContactCfg(glide_friction=0.01), (2.0, 0.0), 10.0)
    assert float(r[-1, 3]) == pytest.approx(2.0 - 0.01 * G * 10.0, abs=0.02)


def test_sideways_speed_dies():
    r = glide(BladeContactCfg(), (2.0, 0.5), 1.0)
    assert abs(float(r[-1, 4])) < 0.02


def test_sideways_speed_is_gone_in_a_few_steps():
    r = glide(BladeContactCfg(), (2.0, 0.5), 0.1)
    assert abs(float(r[10, 4])) < 0.01


def test_sideways_speed_does_not_buzz():
    r = glide(BladeContactCfg(), (2.0, 0.5), 2.0)
    assert float(r[len(r) // 2 :, 4].abs().max()) < 0.02


def test_straight_blade_stays_straight():
    r = glide(BladeContactCfg(), (2.0, 0.0), 5.0)
    assert abs(float(r[-1, 2])) < 1e-6


@pytest.mark.parametrize("v0", [(2.0, 0.0), (1.0, 1.0), (0.0, 2.0)])
def test_energy_never_grows(v0):
    r = glide(BladeContactCfg(), v0, 3.0, yaw=0.4)
    assert float((r[1:, 6] - r[:-1, 6]).max()) < 1e-6


def test_surface_presets_are_ranges():
    for cfg in SURFACES.values():
        for lo, hi in (cfg.glide, cfg.grip, cfg.hardness):
            assert 0 < lo < hi
