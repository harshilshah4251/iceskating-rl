"""Robot modules: what SkateLab needs to know about a robot."""

from .base import BladeMount, CameraMount, RobotModule

__all__ = ["BladeMount", "CameraMount", "RobotModule", "load_robot"]


def load_robot(name: str) -> RobotModule:
    """A built-in robot by name, e.g. ``"microduck"``."""
    if name == "microduck":
        from .microduck import ROBOT

        return ROBOT
    raise KeyError(f"unknown robot {name!r}")
