"""Ice surface presets: ranges drawn per episode.

Each training run ("episode") will draw new friction and hardness values from these ranges. This is called
randomisation: the robot practises on slightly different ice every time, so it does not learn one exact ice that
real ice never matches. Nothing reads these ranges yet; the task code that will is still to be written.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)  # frozen: the values cannot be changed by mistake after the object is made
class SurfaceCfg:
    """Friction and hardness ranges, each drawn uniformly per episode."""

    glide: tuple[float, float]
    """Friction coefficient along the blade."""
    grip: tuple[float, float]
    """Friction coefficient across the blade."""
    hardness: tuple[float, float]
    """Factor on the ice stiffness."""


# Each pair is (lowest, highest). Worn ice has grooves, so it glides worse and grips less.
SMOOTH = SurfaceCfg(glide=(0.006, 0.014), grip=(1.2, 1.8), hardness=(0.8, 1.2))
"""Fresh resurfaced ice."""

SCRATCHED = SurfaceCfg(glide=(0.012, 0.03), grip=(0.8, 1.4), hardness=(0.6, 1.0))
"""Ice worn by many blades."""

SURFACES = {"smooth": SMOOTH, "scratched": SCRATCHED}
"""Ranges are starting points chosen by hand."""
