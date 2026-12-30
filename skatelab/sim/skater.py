"""A robot on blades, standing on the rink.

How to read this file
---------------------
:func:`build_skater` turns a :class:`skatelab.robots.RobotModule` into a ready MuJoCo model in four steps:

1. Load the robot's own XML file as an editable "spec" (MuJoCo's ``MjSpec``: a model you can change in Python).
2. Add a blade body under each foot, and a head camera.
3. Load the rink as a second spec and attach the robot into it.
4. Compile both into one ``MjModel``, and work out the standing pose.

A spec is like a recipe you can still edit. ``compile()`` cooks it into a model you can simulate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from skatelab.physics import BladeContactCfg
from skatelab.robots import RobotModule

from .rink import RinkCfg, rink_xml

BLADES = ("blade_left", "blade_right")  # names we give the two blade bodies, left first like the mounts
CAMERA = "head_cam"  # name of the camera we add to the robot's head


@dataclass
class Skater:
    """The compiled model and what a task needs to drive it. Robot names carry ``prefix``."""

    model: mujoco.MjModel
    robot: RobotModule
    blade_cfg: BladeContactCfg
    prefix: str
    stand_qpos: np.ndarray  # every joint position in the standing pose (MuJoCo calls positions "qpos")
    stand_ctrl: np.ndarray  # motor targets that hold the standing pose (MuJoCo calls motor inputs "ctrl")

    def name(self, element: str) -> str:
        """The name of a robot element in the compiled model."""
        # Attaching puts a prefix on every robot name, e.g. "trunk_base" becomes "microduck/trunk_base".
        return self.prefix + element

    @property
    def blades(self) -> tuple[str, ...]:
        return tuple(self.name(b) for b in BLADES)


def _robot_spec(robot: RobotModule, blade: BladeContactCfg) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(robot.model_path)
    # Mesh paths are relative to the robot file; make them absolute so they survive the attach.
    mesh_dir = Path(robot.model_path).parent / spec.meshdir
    for mesh in spec.meshes:
        mesh.file = str(mesh_dir / mesh.file)
    spec.meshdir = ""
    for name, mount in zip(BLADES, robot.mounts, strict=True):
        # A new body inside the foot body. It has no joint, so it is glued to the foot and moves with it.
        # Its origin is the middle of the blade's edge: this is the point BladeForce treats as the blade centre.
        body = spec.body(mount.foot_body).add_body(name=name, pos=mount.pose[0], quat=mount.pose[1])
        # A small mass for the blade itself. "explicitinertial" means "use these numbers, do not work them out
        # from the shapes", because the shapes below are only pictures.
        body.mass = robot.blade_mass
        body.inertia = [1e-6, 1e-6, 1e-6]
        body.explicitinertial = True
        # Steel runner from the edge up, and a dark holder up to the sole. Pictures only.
        top = robot.holder_height
        for kind, z, half, rgba in (
            ("runner", 0.0035, (blade.length / 2, 0.0015, 0.0035), (0.78, 0.8, 0.85, 1)),  # 7 mm tall, 3 mm wide
            ("holder", (0.007 + top) / 2, (blade.length * 0.32, 0.006, (top - 0.007) / 2 + 0.001), (0.15, 0.15, 0.18, 1)),
        ):
            body.add_geom(
                name=f"{name}_{kind}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=(0, 0, z), size=half, rgba=rgba,
                contype=0, conaffinity=0, group=2,
            )
    if robot.camera is not None:
        # fovy is how wide the camera sees, top to bottom, in degrees.
        body = spec.body(robot.camera.body)
        body.add_camera(name=CAMERA, pos=robot.camera.pose[0], quat=robot.camera.pose[1], fovy=70)
    return spec


def build_skater(robot: RobotModule, rink: RinkCfg | None = None, sink: float = 0.002) -> Skater:
    """The robot on blades at the centre of the rink, in its standing pose with the edges ``sink`` into the ice.

    The blades meet the ice only through the blade force. Every other part of the robot meets a hidden floor, so a
    fall lands on the ice instead of sinking through it.
    """
    robot.validate()
    # Size the ice spring for the whole robot (plus blades) standing on ONE blade.
    blade = BladeContactCfg.for_mass(_total_mass(robot), sink=sink, **robot.blade)
    world = mujoco.MjSpec.from_string(rink_xml(cfg=rink, timestep=robot.timestep))
    # A hidden floor for falls. It collides (the default), so the robot's body and head land on it.
    # The blades never touch it: their shapes have contype="0", and they sit just 2 mm below z = 0.
    # group=4 and a see-through colour keep it out of the pictures.
    world.worldbody.add_geom(
        name="fall_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(60, 60, 0.1), group=4, rgba=(0, 0, 0, 0)
    )
    # Put the robot into the rink world. Its names get the prefix, so they cannot clash with rink names.
    prefix = f"{robot.name}/"
    world.worldbody.add_frame().attach_body(_robot_spec(robot, blade).worldbody.first_body(), prefix, "")
    model = world.compile()

    # Standing pose. qpos holds every joint position in one long list. MuJoCo tells us where each joint's
    # numbers start in that list (jnt_qposadr).
    qpos = model.qpos0.copy()
    # The trunk's "free joint" has 7 numbers: x, y, z, then a 4-number rotation. Index 2 is the height z.
    root = model.body(prefix + robot.root_body).jntadr[0]
    qpos[model.jnt_qposadr[root] + 2] = robot.sole_height - sink  # trunk height so the edges sit `sink` deep
    for joint, angle in robot.stand.items():
        qpos[model.jnt_qposadr[model.joint(prefix + joint).id]] = angle
    # Each motor is a position controller: it pushes its joint toward a target angle. Target = standing angle.
    # actuator_trnid[a, 0] is the joint that motor a drives.
    ctrl = np.array([qpos[model.jnt_qposadr[model.actuator_trnid[a, 0]]] for a in range(model.nu)])
    return Skater(model, robot, blade, prefix, qpos, ctrl)


def _total_mass(robot: RobotModule) -> float:
    # The robot's own mass from its file, plus our blades.
    model = mujoco.MjModel.from_xml_path(robot.model_path)
    return float(model.body_mass.sum()) + robot.blade_mass * len(robot.mounts)
