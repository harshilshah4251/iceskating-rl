"""What SkateLab needs to know about a robot.

Everything else (masses, meshes, joint limits, actuators, the standing pose) stays in the robot's own MuJoCo file,
which SkateLab never edits.

How to read this file
---------------------
To put a new robot on skates, you fill in one :class:`RobotModule`. It answers questions like:

    Which file describes the robot?            model_path
    Which body is the "trunk" we watch?         root_body
    Where do the blades go on the feet?         mounts
    Which joints does the policy move?          action_joints
    Which left joint matches which right one?   mirror
    How does it stand?                          stand

``validate()`` catches common mistakes before you waste time training.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# A pose is "where" plus "how turned":
#   position (x, y, z) in metres,
#   quaternion (w, x, y, z), a 4-number way to store a rotation. (1, 0, 0, 0) means "not turned".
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
class CameraMount:
    """A forward-looking camera fixed to a body; MuJoCo cameras look along their own ``-z``."""

    body: str
    """Name of the body carrying the camera."""
    pose: Pose
    """Camera pose in the body frame."""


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
    stand: dict[str, float] = field(default_factory=dict)
    """Standing joint angles [rad]. Joints not listed stand at 0."""
    head_joints: tuple[str, ...] = ()
    """Neck and head joints. Tasks with ``hold_head`` keep these at their standing angles."""
    camera: CameraMount | None = None
    """Head camera; ``None`` if the robot has none."""
    blade_mass: float = 0.012
    """Mass of one blade and its holder [kg]."""
    holder_height: float = 0.010
    """Gap between the sole and the blade edge [m]."""
    timestep: float = 0.005
    """Physics step the robot model is tuned for [s]."""
    source: str = ""
    """Where the robot model comes from."""
    licence: str = ""
    """Licence of the robot model."""

    def validate(self) -> None:
        """Raise ``ValueError`` if the module is inconsistent."""
        joints = set(self.action_joints)
        if not self.mounts:
            raise ValueError(f"{self.name}: no blade mounts")
        # A set drops repeats, so a shorter set than list means a joint was listed twice.
        if len(joints) != len(self.action_joints):
            raise ValueError(f"{self.name}: duplicate action joints")
        # A rotation quaternion must have length 1 (w^2 + x^2 + y^2 + z^2 = 1), or it also stretches things.
        for mount in self.mounts:
            if abs(sum(c * c for c in mount.pose[1]) - 1) > 1e-4:
                raise ValueError(f"{self.name}: mount quaternion of {mount.foot_body} is not unit length")
        if self.mirror:
            # Every joint the policy moves needs a mirror partner (a middle joint, like the neck, is its own partner).
            if set(self.mirror) != joints:
                raise ValueError(f"{self.name}: the mirror map must cover exactly the action joints")
            # Mirroring twice must give back where you started: left -> right -> left, with the signs cancelling.
            # (Mathematicians call this an "involution".)
            for joint, (other, sign) in self.mirror.items():
                back, back_sign = self.mirror[other]
                if back != joint or sign * back_sign != 1 or abs(sign) != 1:
                    raise ValueError(f"{self.name}: mirror map is not an involution at {joint}")
