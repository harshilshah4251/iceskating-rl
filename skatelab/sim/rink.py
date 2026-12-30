"""A New York style city plaza rink for MuJoCo: plain ice with rounded ends, low boards with string lights, stone
paving, tall buildings and a big holiday tree.

Everything here is for the picture only (``contype="0" conaffinity="0"``): the blade force in
:mod:`skatelab.sim.blade_force` is the only thing that touches the ice.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

VISUAL = 'contype="0" conaffinity="0"'
"""Geoms that only show and never touch anything."""

ICE_THICKNESS = 0.002
"""The ice pieces are thin slabs whose tops sit exactly at z = 0 [m]."""

ICE_STEP = 0.0003
"""Height step between overlapping ice pieces [m]."""

TREE_TIERS = 6
"""Cones stacked to make the holiday tree."""


@dataclass(frozen=True)
class RinkCfg:
    """Rink size and look."""

    length: float = 18.0
    """Length along x [m]."""
    width: float = 9.0
    """Width along y [m]."""
    corner_radius: float = 3.0
    """Radius of the rounded corners [m]."""
    board_height: float = 0.4
    """Height of the boards around the ice [m]."""
    buildings: int = 28
    """Buildings around the plaza."""
    seed: int = 0
    """Seed for building and ornament placement, so every render looks the same."""
    shadow_extent: float = 14.0
    """Size of the area around the centre that gets sharp shadows, and the unit of the fog distances [m]."""


def _geom(name: str, kind: str, pos, size, material: str, euler=None) -> str:
    p = " ".join(f"{v:.4f}" for v in pos)
    s = " ".join(f"{v:.4f}" for v in size)
    e = f' euler="0 0 {euler:.4f}"' if euler is not None else ""
    return f'<geom name="{name}" type="{kind}" pos="{p}" size="{s}"{e} material="{material}" {VISUAL}/>'


def _cone_vertices(sides: int = 12) -> str:
    """A unit cone: radius 1 at z = 0 and the tip at z = 1. MuJoCo meshes are the convex hull of their points."""
    ring = [f"{math.cos(2 * math.pi * k / sides):.4f} {math.sin(2 * math.pi * k / sides):.4f} 0" for k in range(sides)]
    return " ".join(ring) + " 0 0 1"


def outline(cfg: RinkCfg, offset: float, step: float) -> list[tuple[float, float, float]]:
    """Points ``step`` apart along the rounded-rectangle edge pushed out by ``offset``, with the edge direction [rad]."""
    hx, hy, r = cfg.length / 2, cfg.width / 2, cfg.corner_radius
    ax, ay, ro = hx - r, hy - r, r + offset
    pieces = []  # (start, end) of straights and (centre, start angle) of arcs, going anticlockwise from +x.
    corners = ((ax, ay), (-ax, ay), (-ax, -ay), (ax, -ay))
    for k, (cx, cy) in enumerate(corners):
        a0 = k * math.pi / 2
        pieces.append(("arc", cx, cy, a0))
        nx, ny = corners[(k + 1) % 4]
        a1 = a0 + math.pi / 2
        pieces.append(("line", cx + ro * math.cos(a1), cy + ro * math.sin(a1), nx + ro * math.cos(a1), ny + ro * math.sin(a1)))
    points = []
    for piece in pieces:
        if piece[0] == "arc":
            _, cx, cy, a0 = piece
            n = max(2, round(ro * math.pi / 2 / step))
            for i in range(n):
                a = a0 + (i + 0.5) * (math.pi / 2) / n
                points.append((cx + ro * math.cos(a), cy + ro * math.sin(a), a + math.pi / 2))
        else:
            _, x0, y0, x1, y1 = piece
            length = math.hypot(x1 - x0, y1 - y0)
            n = max(1, round(length / step))
            for i in range(n):
                t = (i + 0.5) / n
                points.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0), math.atan2(y1 - y0, x1 - x0)))
    return points


def assets() -> str:
    """Textures and materials."""
    return f"""
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.32 0.45 0.68" rgb2="0.86 0.88 0.92" width="512" height="512"/>
    <texture name="ice" type="2d" builtin="flat" rgb1="0.74 0.83 0.91" mark="random" random="0.004" markrgb="1 1 1" width="1024" height="1024"/>
    <texture name="paving" type="2d" builtin="checker" rgb1="0.62 0.60 0.57" rgb2="0.56 0.54 0.52" mark="edge" markrgb="0.48 0.46 0.44" width="256" height="256"/>
    <texture name="windows_a" type="2d" builtin="checker" rgb1="0.58 0.55 0.50" rgb2="0.22 0.27 0.34" width="64" height="64"/>
    <texture name="windows_b" type="2d" builtin="checker" rgb1="0.70 0.66 0.58" rgb2="0.95 0.83 0.52" width="64" height="64"/>
    <texture name="windows_c" type="2d" builtin="checker" rgb1="0.40 0.42 0.46" rgb2="0.18 0.22 0.28" width="64" height="64"/>
    <material name="ice" texture="ice" texrepeat="5 5" specular="0.5" shininess="0.7"/>
    <material name="paving" texture="paving" texuniform="true" texrepeat="1.5 1.5"/>
    <material name="board" rgba="0.95 0.95 0.93 1"/>
    <material name="rail" rgba="0.20 0.30 0.25 1"/>
    <material name="bulb" rgba="1.0 0.86 0.55 1" emission="1"/>
    <material name="pine" rgba="0.10 0.33 0.18 1"/>
    <material name="trunk" rgba="0.35 0.24 0.14 1"/>
    <material name="gold" rgba="1.0 0.80 0.25 1" emission="0.6" specular="0.8"/>
    <material name="ornament_red" rgba="0.85 0.12 0.15 1" emission="0.3" specular="0.8"/>
    <material name="ornament_blue" rgba="0.20 0.40 0.90 1" emission="0.3" specular="0.8"/>
    <material name="ornament_white" rgba="1 1 1 1" emission="0.6"/>"""


def visual(cfg: RinkCfg) -> str:
    """Light from the camera, shadow sharpness and haze."""
    return f"""
  <statistic extent="{cfg.shadow_extent}" center="0 0 0"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.38 0.38 0.40" diffuse="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
    <quality shadowsize="8192"/>
    <map fogstart="1.2" fogend="5" znear="0.01" zfar="60"/>
    <rgba fog="0.80 0.83 0.88 1" haze="0.86 0.88 0.92 1"/>
  </visual>"""


def ice(cfg: RinkCfg) -> list[str]:
    """Ice with rounded ends: two crossing slabs and a disc in each corner, all with their tops at z = 0."""
    hx, hy, r, t = cfg.length / 2, cfg.width / 2, cfg.corner_radius, ICE_THICKNESS / 2
    # Overlapping pieces sit a fraction of a millimetre apart, or the renderer flickers between them.
    geoms = [
        _geom("ice_long", "box", (0, 0, -t), (hx - r, hy, t), "ice"),
        _geom("ice_wide", "box", (0, 0, -t - ICE_STEP), (hx, hy - r, t), "ice"),
    ]
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        geoms.append(_geom(f"ice_corner_{k}", "cylinder", (sx * (hx - r), sy * (hy - r), -t - 2 * ICE_STEP), (r, t), "ice"))
    return geoms


def boards(cfg: RinkCfg) -> list[str]:
    """Low white boards on the rounded outline, a green top rail, and a string of warm lights along the rail."""
    th, h = 0.04, cfg.board_height
    hx, hy, r = cfg.length / 2, cfg.width / 2, cfg.corner_radius
    geoms = []
    for name, x, y, half, a in (
        ("north", 0, hy + th, hx - r, 0.0),
        ("south", 0, -hy - th, hx - r, 0.0),
        ("east", hx + th, 0, hy - r, math.pi / 2),
        ("west", -hx - th, 0, hy - r, math.pi / 2),
    ):
        geoms.append(_geom(f"board_{name}", "box", (x, y, h / 2), (half, th, h / 2), "board", a))
        geoms.append(_geom(f"rail_{name}", "box", (x, y, h + 0.02), (half, th + 0.02, 0.02), "rail", a))
    # Short pieces around each corner; each piece just covers its own slice of the arc, so neighbours barely overlap.
    pieces = 10
    ro = r + th
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        cx, cy = sx * (hx - r), sy * (hy - r)
        for i in range(pieces):
            a = k * math.pi / 2 + (i + 0.5) * (math.pi / 2) / pieces
            half = ro * math.tan(math.pi / 4 / pieces) + 0.002
            x, y = cx + ro * math.cos(a), cy + ro * math.sin(a)
            geoms.append(_geom(f"board_corner_{k}_{i}", "box", (x, y, h / 2), (half, th, h / 2), "board", a + math.pi / 2))
            geoms.append(_geom(f"rail_corner_{k}_{i}", "box", (x, y, h + 0.02), (half, th + 0.02, 0.02), "rail", a + math.pi / 2))
    for i, (x, y, _) in enumerate(outline(cfg, th, 0.6)):
        geoms.append(_geom(f"bulb_{i}", "sphere", (x, y, h + 0.09), (0.035,), "bulb"))
    return geoms


def plaza(cfg: RinkCfg) -> list[str]:
    """Stone paving around the rink, under the ice."""
    return [f'<geom name="paving" type="plane" pos="0 0 -0.004" size="70 70 0.1" material="paving" {VISUAL}/>']


WINDOW = 3.0
"""One window tile (a lit and an unlit square) per this many metres of wall [m]."""


def _building_layout(cfg: RinkCfg) -> list[tuple[float, float, float, float, float, str]]:
    """``(x, y, half x, half y, height, texture)`` for each building, in a ring with open plaza near the rink."""
    rng = random.Random(cfg.seed)
    clear_x, clear_y = cfg.length / 2 + 14, cfg.width / 2 + 14
    layout = []
    while len(layout) < cfg.buildings:
        x, y = rng.uniform(-65, 65), rng.uniform(-55, 55)
        hx, hy = rng.uniform(4, 8), rng.uniform(4, 8)
        if abs(x) - hx < clear_x and abs(y) - hy < clear_y:
            continue
        layout.append((x, y, hx, hy, rng.uniform(20, 75), rng.choice(("windows_a", "windows_b", "windows_c"))))
    return layout


def building_materials(cfg: RinkCfg) -> str:
    """Box faces ignore ``texuniform``, so each building gets a material whose repeat matches its size."""
    return " ".join(
        f'<material name="building_{k}" texture="{tex}" texrepeat="{2 * max(hx, hy) / WINDOW:.2f} {height / WINDOW:.2f}"/>'
        for k, (_, _, hx, hy, height, tex) in enumerate(_building_layout(cfg))
    )


def buildings(cfg: RinkCfg) -> list[str]:
    """Tall buildings in a ring around the plaza."""
    return [
        _geom(f"building_{k}", "box", (x, y, height / 2), (hx, hy, height / 2), f"building_{k}")
        for k, (x, y, hx, hy, height, _) in enumerate(_building_layout(cfg))
    ]


def holiday_tree(cfg: RinkCfg) -> list[str]:
    """A big tree beyond the west end of the rink: stacked cones, ornaments and a gold star on top."""
    rng = random.Random(cfg.seed + 1)
    x0, height, base = -(cfg.length / 2 + 4.5), 11.0, 3.2
    geoms = [_geom("tree_trunk", "cylinder", (x0, 0, 0.6), (0.35, 0.6), "trunk")]
    tier_h = height / (TREE_TIERS + 1) * 1.7
    for i in range(TREE_TIERS):
        z = 1.0 + i * (height - 1.0 - tier_h) / (TREE_TIERS - 1)
        radius = base * (1 - 0.8 * i / (TREE_TIERS - 1))
        geoms.append(
            f'<geom name="tree_tier_{i}" type="mesh" mesh="tree_cone_{i}" pos="{x0:.3f} 0 {z:.3f}"'
            f' euler="0 0 {0.3 * i:.2f}" material="pine" {VISUAL}/>'
        )
        for j in range(10):
            a = rng.uniform(0, 2 * math.pi)
            f = rng.uniform(0.15, 0.55)
            pos = (x0 + radius * (1 - f) * 1.02 * math.cos(a), radius * (1 - f) * 1.02 * math.sin(a), z + f * tier_h)
            material = rng.choice(("ornament_red", "ornament_blue", "ornament_white", "gold"))
            geoms.append(_geom(f"ornament_{i}_{j}", "sphere", pos, (0.14,), material))
    geoms.append(_geom("tree_star", "sphere", (x0, 0, 1.0 + (height - 1.0 - tier_h) + tier_h + 0.2), (0.4,), "gold"))
    return geoms


def tree_meshes(cfg: RinkCfg) -> str:
    """One cone mesh per tier, scaled to that tier's size."""
    height, base = 11.0, 3.2
    tier_h = height / (TREE_TIERS + 1) * 1.7
    meshes = []
    for i in range(TREE_TIERS):
        radius = base * (1 - 0.8 * i / (TREE_TIERS - 1))
        meshes.append(f'<mesh name="tree_cone_{i}" vertex="{_cone_vertices()}" scale="{radius:.3f} {radius:.3f} {tier_h:.3f}"/>')
    return " ".join(meshes)


def rink_xml(bodies: str = "", cfg: RinkCfg | None = None, timestep: float = 0.005) -> str:
    """A full MuJoCo model: the rink plus ``bodies``, an XML string of extra ``<body>`` elements."""
    cfg = cfg or RinkCfg()
    scenery = "\n    ".join(plaza(cfg) + ice(cfg) + boards(cfg) + buildings(cfg) + holiday_tree(cfg))
    return f"""
<mujoco model="rink">
  <compiler angle="radian"/>
  <option timestep="{timestep}" gravity="0 0 -9.81"/>
  <!-- Shadows and fog are sized by the model extent; the buildings would make it huge and the shadows blocky. -->{visual(cfg)}
  <asset>{assets()}
    {building_materials(cfg)}
    {tree_meshes(cfg)}
  </asset>
  <worldbody>
    <light name="sun" pos="-6 -4 12" dir="0.45 0.3 -1" directional="true" diffuse="0.7 0.7 0.68" specular="0.2 0.2 0.2" castshadow="true"/>
    {scenery}
    {bodies}
  </worldbody>
</mujoco>
"""
