"""What SkateLab needs to know about a robot.

Everything else (masses, meshes, joint limits, actuators, the standing pose) stays in the robot's own MuJoCo file,
which SkateLab never edits.
"""

from __future__ import annotations

from dataclasses import dataclass, field

Pose = tuple[tuple[float, float, float], tuple[float, float, float, float]]
"""Position [m] and unit quaternion ``(w, x, y, z)``."""


@dataclass(frozen=True)
class BladeMount:
    """Where a blade is fixed to a foot."""

    foot_body: str
    """Name of the body the blade is fixed to."""
    pose: Pose
    """Centre of the running edge in the foot-body frame, with ``x`` towards the toe and ``z`` up."""


@dataclass(frozen=True)
class RobotModule:
    """A robot SkateLab can put on blades."""

    name: str
    model_path: str
    """Path to the robot's MuJoCo XML file."""
    root_body: str
    """The body whose pose and velocity the task observes."""
    mounts: tuple[BladeMount, ...]
    """One mount per blade, left blade first."""
    sole_height: float
    """Height of the root body above the edges in the standing pose [m]."""
    action_joints: tuple[str, ...]
    """Joints the policy drives."""
    mirror: dict[str, tuple[str, float]] = field(default_factory=dict)
    """Joint to ``(its left-right counterpart, sign)``. Enables mirrored data augmentation; empty disables it."""
    blade: dict = field(default_factory=dict)
    """:class:`skatelab.physics.BladeContactCfg` fields that suit the robot's size, e.g. blade length."""
    source: str = ""
    """Where the robot model comes from."""
    licence: str = ""
    """Licence of the robot model."""

    def validate(self) -> None:
        """Raise ``ValueError`` if the module is inconsistent."""
        joints = set(self.action_joints)
        if not self.mounts:
            raise ValueError(f"{self.name}: no blade mounts")
        if len(joints) != len(self.action_joints):
            raise ValueError(f"{self.name}: duplicate action joints")
        for mount in self.mounts:
            if abs(sum(c * c for c in mount.pose[1]) - 1) > 1e-4:
                raise ValueError(f"{self.name}: mount quaternion of {mount.foot_body} is not unit length")
        if self.mirror:
            if set(self.mirror) != joints:
                raise ValueError(f"{self.name}: the mirror map must cover exactly the action joints")
            for joint, (other, sign) in self.mirror.items():
                back, back_sign = self.mirror[other]
                if back != joint or sign * back_sign != 1 or abs(sign) != 1:
                    raise ValueError(f"{self.name}: mirror map is not an involution at {joint}")
