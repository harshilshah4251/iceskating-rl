"""Robot module checks."""

import pytest

from skatelab.robots import BladeMount, RobotModule

POSE = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))


def module(**kw):
    base = dict(
        name="test",
        model_path="test.xml",
        root_body="trunk",
        mounts=(BladeMount("left_foot", POSE), BladeMount("right_foot", POSE)),
        sole_height=0.2,
        action_joints=("l_hip", "r_hip"),
        mirror={"l_hip": ("r_hip", 1.0), "r_hip": ("l_hip", 1.0)},
    )
    return RobotModule(**{**base, **kw})


def test_valid_module_passes():
    module().validate()


def test_no_mounts_is_refused():
    with pytest.raises(ValueError, match="no blade mounts"):
        module(mounts=()).validate()


def test_duplicate_joints_are_refused():
    with pytest.raises(ValueError, match="duplicate"):
        module(action_joints=("l_hip", "l_hip")).validate()


def test_non_unit_quaternion_is_refused():
    bad = BladeMount("left_foot", ((0, 0, 0), (2.0, 0, 0, 0)))
    with pytest.raises(ValueError, match="unit length"):
        module(mounts=(bad,)).validate()


def test_mirror_must_cover_the_action_joints():
    with pytest.raises(ValueError, match="cover exactly"):
        module(mirror={"l_hip": ("r_hip", 1.0)}).validate()


def test_mirror_must_be_its_own_opposite():
    with pytest.raises(ValueError, match="involution"):
        module(mirror={"l_hip": ("r_hip", 1.0), "r_hip": ("l_hip", -1.0)}).validate()
