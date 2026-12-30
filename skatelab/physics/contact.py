"""Blade-ice contact force, batched over any number of blades.

Each blade is sampled at stations along its length. Every sample point contributes

* **support**: a spring-damper along the ice normal that never pulls,
* **glide**: Coulomb friction along the blade,
* **grip**: Coulomb friction across it.

Both friction terms oppose the point's velocity and can only remove energy.

The force must be evaluated on every physics step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .terrain import Surface, flat

GRAVITY = 9.81
"""[m/s^2]"""


@dataclass
class BladeContactCfg:
    """Blade geometry and ice contact parameters."""

    length: float = 0.25
    """Running length [m]."""
    glide_friction: float = 0.01
    """Friction coefficient along the blade."""
    grip: float = 1.5
    """Friction coefficient across the blade."""
    stations: int = 9
    """Sample points along the blade."""
    stiffness: float = 4000.0
    """Ice stiffness per blade [N/m]. The default sinks the Microduck about 2 mm on one blade."""
    damping: float | None = None
    """Ice damping per blade [N s/m]. ``None`` gives 0.7 of critical damping for ``damping_mass``."""
    damping_mass: float = 0.821
    """Mass one blade carries, used to derive the default damping [kg]. The default is the Microduck."""
    slip_speed: float = 0.05
    """Width of the smoothed friction law [m/s]."""

    @classmethod
    def for_mass(cls, mass: float, sink: float = 0.002, **kwargs) -> BladeContactCfg:
        """Stiffness and damping for a robot of ``mass`` [kg] that sinks ``sink`` [m] standing on one blade."""
        return cls(stiffness=mass * GRAVITY / sink, damping_mass=mass, **kwargs)

    def point_stiffness(self) -> float:
        """Stiffness of one sample point [N/m]."""
        return self.stiffness / self.stations

    def point_damping(self) -> float:
        """Damping of one sample point [N s/m]."""
        c = 2 * 0.7 * math.sqrt(self.stiffness * self.damping_mass) if self.damping is None else self.damping
        return c / self.stations


class BladeContact:
    """Reference implementation of the contact force in PyTorch."""

    def __init__(self, cfg: BladeContactCfg, device: str = "cpu", dtype: torch.dtype = torch.float32):
        self.cfg = cfg
        x = torch.linspace(-0.48, 0.48, cfg.stations, device=device, dtype=dtype) * cfg.length
        self.points = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], -1)
        self.k = cfg.point_stiffness()
        self.c = cfg.point_damping()

    def __call__(
        self,
        pos: torch.Tensor,
        rot: torch.Tensor,
        lin_vel: torch.Tensor,
        ang_vel: torch.Tensor,
        ref: torch.Tensor,
        surface: Surface | None = None,
        detail: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """World-frame wrench on each blade.

        Args:
            pos: Centre of the running edge ``(..., 3)``.
            rot: Blade orientation ``(..., 3, 3)``; columns are forward, left and up.
            lin_vel: Linear velocity of the body at ``ref`` ``(..., 3)``.
            ang_vel: Angular velocity of the body ``(..., 3)``.
            ref: Point the torque is taken about, usually the body's centre of mass ``(..., 3)``.
            surface: Ice surface, flat by default.
            detail: Also return friction power and stored spring energy.

        Returns:
            Force ``(..., 3)``, torque ``(..., 3)`` and diagnostics: total normal load, plus friction power and
            spring energy when ``detail`` is set.
        """
        c = self.cfg
        surface = surface or flat()
        p = pos.unsqueeze(-2) + self.points @ rot.transpose(-1, -2)
        r = p - ref.unsqueeze(-2)
        v = lin_vel.unsqueeze(-2) + torch.linalg.cross(ang_vel.unsqueeze(-2).expand_as(r), r)
        depth, n = surface(p)
        vn = (v * n).sum(-1)
        fn = torch.where(depth > 0, (self.k * depth - self.c * vn).clamp(min=0), torch.zeros_like(depth))

        fwd = rot[..., :, 0].unsqueeze(-2)
        t = fwd - (fwd * n).sum(-1, keepdim=True) * n
        t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        lat = torch.linalg.cross(n, t)
        vt, vl = (v * t).sum(-1), (v * lat).sum(-1)
        ft = -c.glide_friction * fn * torch.tanh(vt / c.slip_speed)
        fl = -c.grip * fn * torch.tanh(vl / c.slip_speed)
        f = fn.unsqueeze(-1) * n + ft.unsqueeze(-1) * t + fl.unsqueeze(-1) * lat

        force, torque = f.sum(-2), torch.linalg.cross(r, f).sum(-2)
        info = {"load": fn.sum(-1)}
        if detail:
            info["friction_power"] = (ft * vt + fl * vl).sum(-1)
            info["spring_energy"] = 0.5 * self.k * (depth.clamp(min=0) ** 2).sum(-1)
        return force, torque, info
