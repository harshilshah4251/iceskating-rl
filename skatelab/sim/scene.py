"""Small MuJoCo scenes for checking the blade force.

The test "sled" is the simplest thing that can skate: one blade with a weight on it, and no robot. Its joints let it
move in every way a blade moves on flat ice, so the tests can check the blade force alone against hand formulas.
"""

from __future__ import annotations

from .rink import RinkCfg, rink_xml


def sled_xml(mass: float = 0.821, inertia: float = 0.004, length: float = 0.25, rink: RinkCfg | None = None) -> str:
    """One blade on the rink that can slide in x, y and z and turn about the vertical.

    MuJoCo's own contacts are off; the blade force is the only thing touching the ice.
    """
    # Joints, in MuJoCo terms:
    #   "slide" lets a body move along an axis, "hinge" lets it turn about an axis.
    # Three slides (x, y, z) plus one hinge (yaw, a turn about "up") is exactly how a level blade can move.
    # There is no roll or pitch joint, so the blade always stays level. That keeps the tests simple.
    # <inertial> sets the mass and how hard it is to spin (diaginertia, in kg m^2).
    # The box geom is only a picture: contype="0" conaffinity="0" means it never collides with anything.
    blade = f"""
    <body name="blade" pos="0 0 0">
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="y" type="slide" axis="0 1 0"/>
      <joint name="z" type="slide" axis="0 0 1"/>
      <joint name="yaw" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="{mass}" diaginertia="{inertia} {inertia} {inertia}"/>
      <geom type="box" size="{length / 2} 0.01 0.005" rgba="0.2 0.3 0.8 1" contype="0" conaffinity="0"/>
    </body>"""
    return rink_xml(blade, rink)  # put the blade on the rink and return the whole model as XML text
