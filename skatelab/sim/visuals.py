"""Things drawn on top of the simulation for videos only: blade marks, a camera inset and text labels.

None of this changes the physics. Blade marks are extra shapes added to the picture after MuJoCo has prepared it.
The inset and labels are drawn on the finished image with PIL, a Python image library.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = Path("/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono-Bold.ttf")


class BladeMarks:
    """Scratches left on the ice behind loaded blades. They exist only in the picture, never in the physics."""

    def __init__(self, model, blades, min_load: float = 0.5, spacing: float = 0.01, rgba=(0.62, 0.72, 0.82, 0.9)):
        self.ids = [model.body(b).id for b in blades]
        # min_load: a blade must press with at least this many newtons to leave a mark.
        # spacing: only add a new point once the blade has moved this far [m], so trails stay small.
        self.min_load, self.spacing, self.rgba = min_load, spacing, np.array(rgba, dtype=np.float32)
        # One list of trails per blade. A trail is a list of points; a lifted blade starts a new trail.
        self.trails: list[list[list[np.ndarray]]] = [[] for _ in blades]

    def record(self, data) -> None:
        """Extend a blade's trail while it presses on the ice; start a new trail when it lifts."""
        for trail, i in zip(self.trails, self.ids, strict=True):
            p = data.xpos[i].copy()
            p[2] = 0.0012  # draw the mark just above the ice top, so it is not hidden inside it
            # xfrc_applied[i, 2] is the up force BladeForce put on this blade: how hard it presses on the ice.
            if data.xfrc_applied[i, 2] < self.min_load:
                if trail and trail[-1]:
                    trail.append([])  # the blade lifted: end this trail, the next point starts a new one
                continue
            if not trail:
                trail.append([])
            if not trail[-1] or np.linalg.norm(p - trail[-1][-1]) >= self.spacing:
                trail[-1].append(p)

    def draw(self, scene) -> None:
        """Add the trails to a scene after ``update_scene``, as thin flat capsules."""
        # ``scene`` is MuJoCo's list of shapes to draw this frame. We add one thin capsule (a rod with round
        # ends) between each pair of neighbouring trail points.
        for trail in self.trails:
            for segment in trail:
                for a, b in zip(segment[:-1], segment[1:], strict=False):
                    if scene.ngeom >= scene.maxgeom:  # the scene list is full; stop rather than crash
                        return
                    geom = scene.geoms[scene.ngeom]
                    mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9), self.rgba)
                    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0015, a, b)  # 1.5 mm thick, from a to b
                    scene.ngeom += 1


def _font(size: int):
    return ImageFont.truetype(str(FONT), size) if FONT.exists() else ImageFont.load_default()


def _label(draw, xy, text, size, anchor="la"):
    # White text on a rounded grey box. ``anchor`` says which corner of the text sits at xy:
    # "la" = left-top, "ld" = left-bottom, "rd" = right-bottom, "mt" = middle-top.
    font = _font(size)
    box = draw.textbbox(xy, text, font=font, anchor=anchor)
    pad = size // 3
    draw.rounded_rectangle((box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad), radius=pad, fill=(70, 74, 84, 200))
    draw.text(xy, text, font=font, fill=(255, 255, 255, 255), anchor=anchor)


def compose(frame: np.ndarray, inset: np.ndarray | None = None, inset_label: str = "", corners: dict | None = None):
    """The frame with an optional camera inset (top right) and labels at ``top_left``, ``bottom_left``,
    ``bottom_right``."""
    h, w, _ = frame.shape
    image = Image.fromarray(frame).convert("RGBA")
    # Draw on a see-through layer, then lay it over the frame. That lets the label boxes be partly see-through.
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    size = max(12, h // 26)  # text size grows with the picture size
    m = size  # margin from the picture edge
    if inset is not None:
        iw = w // 4  # the inset is a quarter of the picture wide
        ih = iw * inset.shape[0] // inset.shape[1]  # keep its shape (64 x 48 stays 4 : 3)
        small = Image.fromarray(inset).resize((iw, ih), Image.NEAREST)  # Keep the pixels big, like the real camera.
        x0, y0 = w - iw - m, m * 3
        draw.rectangle((x0 - 2, y0 - 2, x0 + iw + 1, y0 + ih + 1), outline=(255, 255, 255, 255), width=2)
        layer.paste(small.convert("RGBA"), (x0, y0))
        if inset_label:
            _label(draw, (x0 + iw // 2, y0 + ih + m), inset_label, int(size * 0.8), anchor="mt")
    for key, xy, anchor in (
        ("top_left", (m, m), "la"),
        ("bottom_left", (m, h - m), "ld"),
        ("bottom_right", (w - m, h - m), "rd"),
    ):
        if corners and corners.get(key):
            _label(draw, xy, corners[key], size if key == "top_left" else int(size * 0.85), anchor=anchor)
    return np.asarray(Image.alpha_composite(image, layer).convert("RGB"))
