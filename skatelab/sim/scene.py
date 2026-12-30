"""Small MuJoCo scenes for checking the blade force."""

from __future__ import annotations


def sled_xml(mass: float = 0.737, inertia: float = 0.004, length: float = 0.25) -> str:
    """One blade on flat ice that can slide in x, y and z and turn about the vertical.

    MuJoCo's own contacts are off; the blade force is the only thing touching the ice.
    """
    return f"""
<mujoco>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="ice" type="plane" size="30 30 0.1" rgba="0.85 0.93 1 1" contype="0" conaffinity="0"/>
    <body name="blade" pos="0 0 0">
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="y" type="slide" axis="0 1 0"/>
      <joint name="z" type="slide" axis="0 0 1"/>
      <joint name="yaw" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="{mass}" diaginertia="{inertia} {inertia} {inertia}"/>
      <geom type="box" size="{length / 2} 0.01 0.005" rgba="0.2 0.3 0.8 1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
</mujoco>
"""
