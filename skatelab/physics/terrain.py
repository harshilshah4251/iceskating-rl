"""Ice surfaces: depth below the surface and the surface normal at world points.

A "surface" answers two questions for any point in the world:

1. How deep is this point below the ice? (positive = under the ice, negative = in the air)
2. Which way is "up" from the ice at this point? (the surface normal, a unit-length arrow)

The contact force in :mod:`skatelab.physics.contact` only ever asks these two questions, so a different rink shape
(a tilted rink, a bumpy pond) only needs a new surface function here, not a new force law.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

# A type name for "any function that takes points and returns (depth, normal)".
# ``(..., 3)`` means "any number of points, each with an x, y and z".
Surface = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
"""Maps points ``(..., 3)`` to depth below the ice ``(...)`` and the upward normal ``(..., 3)``."""


def flat() -> Surface:
    """Level ice at height zero."""

    def surface(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # On level ice, "up" is the same everywhere: the arrow (0, 0, 1).
        n = torch.zeros_like(p)  # one zero arrow per point, same shape as p
        n[..., 2] = 1  # set the z part of every arrow to 1
        # The ice top is at z = 0, so a point at height z is -z below it.
        # Example: z = -0.002 m gives depth +0.002 m (2 mm under the ice).
        return -p[..., 2], n

    return surface
