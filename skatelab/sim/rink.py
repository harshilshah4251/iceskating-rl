"""A New York style city plaza rink for MuJoCo: plain ice with rounded ends, low boards with string lights, stone
paving, tall buildings and a big holiday tree.

Everything here is for the picture only (``contype="0" conaffinity="0"``): the blade force in
:mod:`skatelab.sim.blade_force` is the only thing that touches the ice.

How to read this file
---------------------
A MuJoCo world is one XML text. This file builds that text with Python, piece by piece:

    rink_xml()            the whole model: settings, then <asset>, then <worldbody>
      visual()            lights, shadows, fog
      assets()            colours and textures (how things look)
      building_materials  one window pattern per building
      tree_meshes         cone shapes for the holiday tree
      plaza()             stone paving under everything
      ice()               the ice, with rounded ends
      boards()            the low wall, its top rail and the string of lights
      buildings()         the skyscrapers
      holiday_tree()      the tree, ornaments and star

Each piece returns XML strings. ``_geom`` writes one shape ("geom") as XML.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

# MuJoCo checks two numbers on every shape to decide what it can collide with. Setting both to 0 means "never
# collide": the shape is only drawn. Every piece of scenery uses this, so only our blade force touches the ice.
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
    # One shape as XML. ``kind`` is box, cylinder, sphere, plane or mesh.
    # ``size`` means different things per kind: a box takes half-lengths (x, y, z), a cylinder takes
    # (radius, half-height), a sphere takes (radius,).
    # ``euler`` turns the shape about the vertical axis, in radians (rink_xml sets angle="radian").
    p = " ".join(f"{v:.4f}" for v in pos)
    s = " ".join(f"{v:.4f}" for v in size)
    e = f' euler="0 0 {euler:.4f}"' if euler is not None else ""
    return f'<geom name="{name}" type="{kind}" pos="{p}" size="{s}"{e} material="{material}" {VISUAL}/>'


def _cone_vertices(sides: int = 12) -> str:
    """A unit cone: radius 1 at z = 0 and the tip at z = 1. MuJoCo meshes are the convex hull of their points."""
    # MuJoCo has no cone shape. We list points on a circle at the bottom plus one point at the top.
    # MuJoCo wraps the tightest skin around those points (the "convex hull"), which is a cone.
    ring = [f"{math.cos(2 * math.pi * k / sides):.4f} {math.sin(2 * math.pi * k / sides):.4f} 0" for k in range(sides)]
    return " ".join(ring) + " 0 0 1"


def outline(cfg: RinkCfg, offset: float, step: float) -> list[tuple[float, float, float]]:
    """Points ``step`` apart along the rounded-rectangle edge pushed out by ``offset``, with the edge direction [rad]."""
    # The rink edge is a "rounded rectangle": 4 straight sides joined by 4 quarter circles.
    # We walk around it anticlockwise, one quarter circle then one straight side, four times.
    hx, hy, r = cfg.length / 2, cfg.width / 2, cfg.corner_radius
    ax, ay, ro = hx - r, hy - r, r + offset  # corner circle centres are at (+-ax, +-ay); ro is the walking radius
    pieces = []  # (start, end) of straights and (centre, start angle) of arcs, going anticlockwise from +x.
    corners = ((ax, ay), (-ax, ay), (-ax, -ay), (ax, -ay))
    for k, (cx, cy) in enumerate(corners):
        a0 = k * math.pi / 2  # each corner covers a quarter turn: 0-90, 90-180, 180-270, 270-360 degrees
        pieces.append(("arc", cx, cy, a0))
        nx, ny = corners[(k + 1) % 4]  # the next corner
        a1 = a0 + math.pi / 2
        pieces.append(("line", cx + ro * math.cos(a1), cy + ro * math.sin(a1), nx + ro * math.cos(a1), ny + ro * math.sin(a1)))
    points = []
    for piece in pieces:
        if piece[0] == "arc":
            _, cx, cy, a0 = piece
            n = max(2, round(ro * math.pi / 2 / step))  # how many points fit on this quarter circle
            for i in range(n):
                a = a0 + (i + 0.5) * (math.pi / 2) / n
                # The edge direction on a circle is 90 degrees ahead of the angle from the centre.
                points.append((cx + ro * math.cos(a), cy + ro * math.sin(a), a + math.pi / 2))
        else:
            _, x0, y0, x1, y1 = piece
            length = math.hypot(x1 - x0, y1 - y0)
            n = max(1, round(length / step))
            for i in range(n):
                t = (i + 0.5) / n  # 0 at the start of the side, 1 at the end
                points.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0), math.atan2(y1 - y0, x1 - x0)))
    return points


def assets() -> str:
    """Textures and materials."""
    # A texture is an image. A material is how a surface looks: a texture or plain colour (rgba), plus shine.
    #   builtin="gradient"  makes a sky that fades from rgb1 at the top to rgb2 at the horizon
    #   builtin="flat"      one colour; mark="random" sprinkles specks (frost on the ice)
    #   builtin="checker"   two colours in squares (paving stones, and lit and unlit windows)
    #   texrepeat           how many times the image repeats across a surface
    #   texuniform="true"   repeat per metre instead of per surface (works on planes, not on boxes)
    #   emission="1"        the surface glows, so light bulbs look lit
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
    # <statistic extent>: MuJoCo sizes the shadow area and the fog by the model's size. The buildings make the model
    #   about 140 m wide, which made the duck's shadow blocky, so we set the size by hand.
    # offwidth/offheight: the biggest picture we can render with no screen.
    # headlight: a soft light that comes from the camera, so no side is pitch black.
    # shadowsize: the shadow image resolution. Bigger means sharper shadows.
    # fogstart/fogend: in units of the extent. Fog starts at 1.2 x 14 = 17 m and is full at 5 x 14 = 70 m.
    # znear: the closest distance the camera can draw. Small, because the duck is small and the camera close.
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
    # A rounded rectangle built from simple shapes:
    #   one long slab that reaches the ends but stops short of the corners,
    #   one wide slab that reaches the sides but stops short of the corners,
    #   one disc in each corner to fill the rounded part.
    # Seen from above, together they make the rounded shape.
    hx, hy, r, t = cfg.length / 2, cfg.width / 2, cfg.corner_radius, ICE_THICKNESS / 2
    # Overlapping pieces sit a fraction of a millimetre apart, or the renderer flickers between them.
    geoms = [
        _geom("ice_long", "box", (0, 0, -t), (hx - r, hy, t), "ice"),
        _geom("ice_wide", "box", (0, 0, -t - ICE_STEP), (hx, hy - r, t), "ice"),
    ]
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):  # the four corners: (+,+), (-,+), ...
        geoms.append(_geom(f"ice_corner_{k}", "cylinder", (sx * (hx - r), sy * (hy - r), -t - 2 * ICE_STEP), (r, t), "ice"))
    return geoms


def boards(cfg: RinkCfg) -> list[str]:
    """Low white boards on the rounded outline, a green top rail, and a string of warm lights along the rail."""
    th, h = 0.04, cfg.board_height  # half-thickness of the wall, and its height
    hx, hy, r = cfg.length / 2, cfg.width / 2, cfg.corner_radius
    geoms = []
    # The four straight walls, each one long box. east and west are turned 90 degrees (pi / 2 radians).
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
        cx, cy = sx * (hx - r), sy * (hy - r)  # centre of this corner's circle
        for i in range(pieces):
            a = k * math.pi / 2 + (i + 0.5) * (math.pi / 2) / pieces  # angle to the middle of this piece
            # A straight piece that just reaches its slice of the arc: half-length = radius x tan(half the slice).
            half = ro * math.tan(math.pi / 4 / pieces) + 0.002
            x, y = cx + ro * math.cos(a), cy + ro * math.sin(a)
            # a + 90 degrees turns each piece to run along the curve, not across it.
            geoms.append(_geom(f"board_corner_{k}_{i}", "box", (x, y, h / 2), (half, th, h / 2), "board", a + math.pi / 2))
            geoms.append(_geom(f"rail_corner_{k}_{i}", "box", (x, y, h + 0.02), (half, th + 0.02, 0.02), "rail", a + math.pi / 2))
    # One glowing bulb every 0.6 m along the top of the rail.
    for i, (x, y, _) in enumerate(outline(cfg, th, 0.6)):
        geoms.append(_geom(f"bulb_{i}", "sphere", (x, y, h + 0.09), (0.035,), "bulb"))
    return geoms


def plaza(cfg: RinkCfg) -> list[str]:
    """Stone paving around the rink, under the ice."""
    # A "plane" is a flat ground that is drawn to the horizon. It sits 4 mm below the ice so it never covers it.
    return [f'<geom name="paving" type="plane" pos="0 0 -0.004" size="70 70 0.1" material="paving" {VISUAL}/>']


WINDOW = 3.0
"""One window tile (a lit and an unlit square) per this many metres of wall [m]."""


def _building_layout(cfg: RinkCfg) -> list[tuple[float, float, float, float, float, str]]:
    """``(x, y, half x, half y, height, texture)`` for each building, in a ring with open plaza near the rink."""
    # Random places and sizes, but from a fixed seed, so every run builds the same city.
    rng = random.Random(cfg.seed)
    clear_x, clear_y = cfg.length / 2 + 14, cfg.width / 2 + 14  # keep 14 m of open plaza around the rink
    layout = []
    while len(layout) < cfg.buildings:
        x, y = rng.uniform(-65, 65), rng.uniform(-55, 55)
        hx, hy = rng.uniform(4, 8), rng.uniform(4, 8)
        if abs(x) - hx < clear_x and abs(y) - hy < clear_y:  # it would stand in the open plaza: try again
            continue
        layout.append((x, y, hx, hy, rng.uniform(20, 75), rng.choice(("windows_a", "windows_b", "windows_c"))))
    return layout


def building_materials(cfg: RinkCfg) -> str:
    """Box faces ignore ``texuniform``, so each building gets a material whose repeat matches its size."""
    # Example: a building 12 m wide and 60 m tall repeats the window tile 12 / 3 = 4 times across
    # and 60 / 3 = 20 times up, so each window is about 1.5 m, whatever the building size.
    return " ".join(
        f'<material name="building_{k}" texture="{tex}" texrepeat="{2 * max(hx, hy) / WINDOW:.2f} {height / WINDOW:.2f}"/>'
        for k, (_, _, hx, hy, height, tex) in enumerate(_building_layout(cfg))
    )


def buildings(cfg: RinkCfg) -> list[str]:
    """Tall buildings in a ring around the plaza."""
    # A box's position is its centre, so a building of height H stands at z = H / 2 to sit on the ground.
    return [
        _geom(f"building_{k}", "box", (x, y, height / 2), (hx, hy, height / 2), f"building_{k}")
        for k, (x, y, hx, hy, height, _) in enumerate(_building_layout(cfg))
    ]


def holiday_tree(cfg: RinkCfg) -> list[str]:
    """A big tree beyond the west end of the rink: stacked cones, ornaments and a gold star on top."""
    rng = random.Random(cfg.seed + 1)  # its own seed, so adding buildings does not move the ornaments
    x0, height, base = -(cfg.length / 2 + 4.5), 11.0, 3.2  # 4.5 m past the west end, 11 m tall, 3.2 m wide at the base
    geoms = [_geom("tree_trunk", "cylinder", (x0, 0, 0.6), (0.35, 0.6), "trunk")]
    tier_h = height / (TREE_TIERS + 1) * 1.7  # each cone is taller than the gap between them, so they overlap
    for i in range(TREE_TIERS):
        z = 1.0 + i * (height - 1.0 - tier_h) / (TREE_TIERS - 1)  # bottom of this cone; cones are spread evenly
        radius = base * (1 - 0.8 * i / (TREE_TIERS - 1))  # each cone is narrower; the top one is 20% of the base
        # Each cone is turned a little (0.3 rad per tier) so the flat faces do not line up.
        geoms.append(
            f'<geom name="tree_tier_{i}" type="mesh" mesh="tree_cone_{i}" pos="{x0:.3f} 0 {z:.3f}"'
            f' euler="0 0 {0.3 * i:.2f}" material="pine" {VISUAL}/>'
        )
        # 10 ornaments per cone, placed just outside the cone's surface at a random angle and height.
        for j in range(10):
            a = rng.uniform(0, 2 * math.pi)  # around the tree
            f = rng.uniform(0.15, 0.55)  # how far up the cone: 0 = bottom edge, 1 = tip
            # A cone gets narrower as you go up: at fraction f its radius is radius x (1 - f).
            pos = (x0 + radius * (1 - f) * 1.02 * math.cos(a), radius * (1 - f) * 1.02 * math.sin(a), z + f * tier_h)
            material = rng.choice(("ornament_red", "ornament_blue", "ornament_white", "gold"))
            geoms.append(_geom(f"ornament_{i}_{j}", "sphere", pos, (0.14,), material))
    # The star sits just above the tip of the top cone.
    geoms.append(_geom("tree_star", "sphere", (x0, 0, 1.0 + (height - 1.0 - tier_h) + tier_h + 0.2), (0.4,), "gold"))
    return geoms


def tree_meshes(cfg: RinkCfg) -> str:
    """One cone mesh per tier, scaled to that tier's size."""
    # A mesh is stretched with ``scale`` when it is defined, so each tree tier needs its own copy of the cone.
    # These numbers must match holiday_tree().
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
    # The outline of every MuJoCo model:
    #   <compiler>   angle="radian": every angle in this file is in radians (MuJoCo's default is degrees!)
    #   <option>     the physics step (timestep, in seconds) and gravity
    #   <asset>      textures, materials and meshes, defined once and used by name
    #   <worldbody>  everything in the world: the sun, the scenery, then the robot or test blade (``bodies``)
    # The sun is a "directional" light: parallel rays, like real sunlight. It points down and a little sideways,
    # so shadows fall at a slant.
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
