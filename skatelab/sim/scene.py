"""Small MuJoCo scenes for checking the blade force."""

from __future__ import annotations


def sled_xml(mass: float = 0.821, inertia: float = 0.004, length: float = 0.25) -> str:
    """One blade on flat ice that can slide in x, y and z and turn about the vertical.

    MuJoCo's own contacts are off; the blade force is the only thing touching the ice.
    """
    return f"""
<mujoco>
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <visual>
    <headlight ambient="0.3 0.3 0.3" diffuse="0.4 0.4 0.4"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.7 0.9" rgb2="0.95 0.97 1" width="512" height="512"/>
    <texture name="ice" type="2d" builtin="checker" rgb1="0.82 0.9 0.98" rgb2="0.7 0.82 0.94" width="512" height="512"/>
    <material name="ice" texture="ice" texrepeat="20 20" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 5" dir="0 0 -1" directional="true" diffuse="0.5 0.5 0.5" castshadow="false"/>
    <geom name="ice" type="plane" size="30 30 0.1" material="ice" contype="0" conaffinity="0"/>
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
