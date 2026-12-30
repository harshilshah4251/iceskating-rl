"""An outdoor ice rink for MuJoCo: sky, ice, markings, boards, snow and trees.

Everything here is for the picture only (``contype="0" conaffinity="0"``): the blade force in
:mod:`skatelab.sim.blade_force` is the only thing that touches the ice.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

TREE_SIZES = (0.8, 1.1, 1.4)
"""Tree heights are drawn from these scales; each scale has its own cone meshes."""

TIERS = ((0.45, 0.9, 1.4), (1.2, 0.65, 1.2))
"""Pine cones per tree: (base height, radius, height) [m] at scale 1."""

ICE_TOP = 0.001
"""Top of the painted lines [m]. A hair above the ice, so the lines do not flicker against it."""

VISUAL = 'contype="0" conaffinity="0"'
"""Geoms that only show and never touch anything."""


@dataclass(frozen=True)
class RinkCfg:
    """Rink size and look."""

    length: float = 20.0
    """Length along x [m]."""
    width: float = 10.0
    """Width along y [m]."""
    board_height: float = 0.5
    """Height of the boards around the ice [m]."""
    trees: int = 40
    """Trees planted outside the boards."""
    seed: int = 0
    """Seed for tree positions, so every render looks the same."""


def _box(name: str, pos, half, material: str) -> str:
    p = " ".join(f"{v:.4f}" for v in pos)
    s = " ".join(f"{v:.4f}" for v in half)
    return f'<geom name="{name}" type="box" pos="{p}" size="{s}" material="{material}" {VISUAL}/>'


def _cone_vertices(sides: int = 10) -> str:
    """A unit cone: radius 1 at z = 0 and the tip at z = 1. MuJoCo meshes are the convex hull of their points."""
    ring = [f"{math.cos(2 * math.pi * k / sides):.4f} {math.sin(2 * math.pi * k / sides):.4f} 0" for k in range(sides)]
    return " ".join(ring) + " 0 0 1"


def assets() -> str:
    """Textures, materials and the cone meshes for the trees."""
    cones = []
    for i, s in enumerate(TREE_SIZES):
        for j, (_, r, h) in enumerate(TIERS):
            cones.append(f'<mesh name="cone_{i}_{j}" vertex="{_cone_vertices()}" scale="{r * s:.3f} {r * s:.3f} {h * s:.3f}"/>')
    return f"""
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.45 0.62 0.86" rgb2="0.92 0.95 1" width="512" height="512"/>
    <texture name="ice" type="2d" builtin="flat" rgb1="0.86 0.92 0.97" mark="random" random="0.004" markrgb="1 1 1" width="1024" height="1024"/>
    <texture name="snow" type="2d" builtin="flat" rgb1="0.92 0.94 0.97" mark="random" random="0.02" markrgb="0.82 0.85 0.9" width="512" height="512"/>
    <material name="ice" texture="ice" texrepeat="6 6" reflectance="0.25" specular="0.6" shininess="0.8"/>
    <material name="snow" texture="snow" texrepeat="30 30"/>
    <material name="red_line" rgba="0.80 0.12 0.15 1"/>
    <material name="blue_line" rgba="0.12 0.30 0.75 1"/>
    <material name="ice_paint" rgba="0.86 0.92 0.97 1"/>
    <material name="board" rgba="0.96 0.96 0.96 1"/>
    <material name="kick" rgba="0.95 0.45 0.10 1"/>
    <material name="trunk" rgba="0.40 0.27 0.15 1"/>
    <material name="pine" rgba="0.12 0.38 0.20 1"/>
    {" ".join(cones)}"""


def visual() -> str:
    """Light from the camera, shadow sharpness and fog."""
    return """
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.35 0.35 0.38" diffuse="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
    <quality shadowsize="4096"/>
    <map fogstart="1.5" fogend="5" znear="0.01"/>
    <rgba fog="0.85 0.9 0.97 1" haze="0.9 0.94 1 1"/>
  </visual>"""


def markings(cfg: RinkCfg) -> list[str]:
    """Red centre line, two blue lines, two red goal lines and a centre circle."""
    # Each layer sits clearly above the one under it, or the renderer flickers between them.
    ring, disc, line, dot = 0.3 * ICE_TOP, 0.6 * ICE_TOP, ICE_TOP, 1.3 * ICE_TOP
    w, half_y = 0.15, cfg.width / 2
    blue_x, goal_x = cfg.length * 0.16, cfg.length * 0.44
    geoms = [_box("centre_line", (0, 0, line / 2), (w / 2, half_y, line / 2), "red_line")]
    for k, sign in enumerate((-1, 1)):
        geoms.append(_box(f"blue_line_{k}", (sign * blue_x, 0, line / 2), (w / 2, half_y, line / 2), "blue_line"))
        geoms.append(_box(f"goal_line_{k}", (sign * goal_x, 0, line / 2), (0.03, half_y * 0.92, line / 2), "red_line"))
    # A ring is a thin red disc with a slightly smaller ice-coloured disc on top of it.
    geoms.append(f'<geom name="circle" type="cylinder" pos="0 0 {ring / 2}" size="1.6 {ring / 2}" material="red_line" {VISUAL}/>')
    geoms.append(f'<geom name="circle_inner" type="cylinder" pos="0 0 {disc / 2}" size="1.53 {disc / 2}" material="ice_paint" {VISUAL}/>')
    geoms.append(f'<geom name="centre_dot" type="cylinder" pos="0 0 {dot / 2}" size="0.15 {dot / 2}" material="blue_line" {VISUAL}/>')
    return geoms


def boards(cfg: RinkCfg) -> list[str]:
    """White boards on all four sides, with an orange strip along the bottom."""
    hx, hy, h, th = cfg.length / 2, cfg.width / 2, cfg.board_height, 0.05
    geoms = []
    for name, pos, half in (
        ("north", (0, hy + th, h / 2), (hx + 2 * th, th, h / 2)),
        ("south", (0, -hy - th, h / 2), (hx + 2 * th, th, h / 2)),
        ("east", (hx + th, 0, h / 2), (th, hy, h / 2)),
        ("west", (-hx - th, 0, h / 2), (th, hy, h / 2)),
    ):
        geoms.append(_box(f"board_{name}", pos, half, "board"))
        geoms.append(_box(f"kick_{name}", (pos[0], pos[1], 0.06), (half[0] + 0.002, half[1] + 0.002, 0.06), "kick"))
    return geoms


def snow_and_trees(cfg: RinkCfg) -> list[str]:
    """Snow ground outside the rink and pine trees: a trunk with two stacked cones."""
    rng = random.Random(cfg.seed)
    geoms = [f'<geom name="snow" type="plane" pos="0 0 -0.003" size="60 60 0.1" material="snow" {VISUAL}/>']
    hx, hy = cfg.length / 2 + 1.5, cfg.width / 2 + 1.5
    for k in range(cfg.trees):
        x, y = 0.0, 0.0
        while abs(x) <= hx and abs(y) <= hy:
            x, y = rng.uniform(-hx - 12, hx + 12), rng.uniform(-hy - 10, hy + 10)
        i = rng.randrange(len(TREE_SIZES))
        s = TREE_SIZES[i]
        trunk = f"{0.08 * s:.3f} {0.25 * s:.3f}"
        geoms.append(f'<geom name="trunk_{k}" type="cylinder" pos="{x:.2f} {y:.2f} {0.25 * s:.3f}" size="{trunk}" material="trunk" {VISUAL}/>')
        for j, (z, _, _) in enumerate(TIERS):
            geoms.append(f'<geom name="pine_{k}_{j}" type="mesh" mesh="cone_{i}_{j}" pos="{x:.2f} {y:.2f} {z * s:.3f}" material="pine" {VISUAL}/>')
    return geoms


def rink_xml(bodies: str = "", cfg: RinkCfg | None = None, timestep: float = 0.005) -> str:
    """A full MuJoCo model: the rink plus ``bodies``, an XML string of extra ``<body>`` elements."""
    cfg = cfg or RinkCfg()
    scenery = "\n    ".join(markings(cfg) + boards(cfg) + snow_and_trees(cfg))
    return f"""
<mujoco model="rink">
  <option timestep="{timestep}" gravity="0 0 -9.81"/>
  {visual()}
  <asset>{assets()}
  </asset>
  <worldbody>
    <light name="sun" pos="-6 -4 12" dir="0.45 0.3 -1" directional="true" diffuse="0.7 0.7 0.68" specular="0.2 0.2 0.2" castshadow="true"/>
    <geom name="ice" type="plane" size="{cfg.length / 2} {cfg.width / 2} 0.1" material="ice" {VISUAL}/>
    {scenery}
    {bodies}
  </worldbody>
</mujoco>
"""
