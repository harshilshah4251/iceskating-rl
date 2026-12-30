"""Ice surfaces: depth below the surface and the surface normal at world points."""

from __future__ import annotations

from collections.abc import Callable

import torch

Surface = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
"""Maps points ``(..., 3)`` to depth below the ice ``(...)`` and the upward normal ``(..., 3)``."""


def flat() -> Surface:
    """Level ice at height zero."""

    def surface(p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = torch.zeros_like(p)
        n[..., 2] = 1
        return -p[..., 2], n

    return surface
