"""Blade-ice contact force, batched over any number of blades.

Each blade is sampled at stations along its length. Every sample point contributes

* **support**: a spring-damper along the ice normal that never pulls,
* **glide**: Coulomb friction along the blade,
* **grip**: Coulomb friction across it.

Both friction terms oppose the point's velocity and can only remove energy.

The force must be evaluated on every physics step.

How to read this file
---------------------
A real blade touches the ice along a thin line. We cannot compute forces on a line, so we put a few sample points
(called "stations") along the blade and compute a small force at each one. Adding the small forces up gives the
total force and twist (torque) on the blade.

Every station gets three small forces:

    support  pushes UP, like a stiff spring under the point. It holds the robot's weight.
    glide    pushes BACK along the blade. It is tiny (friction 0.01), so the blade slides easily.
    grip     pushes ACROSS the blade. It is big (friction 1.5), so the blade does not slide sideways.

That difference between "easy along" and "hard across" is what lets a skater push off and steer.

All maths here is done with PyTorch tensors, so one call can handle many points, blades and robots at once.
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
        # A spring holds a weight when  stiffness x sink = weight = mass x g,
        # so  stiffness = mass x g / sink.  Example: 0.821 kg, 2 mm  ->  0.821 x 9.81 / 0.002 = 4027 N/m.
        # Sizing for ONE blade is on purpose: in a skating stroke one blade carries the whole robot.
        return cls(stiffness=mass * GRAVITY / sink, damping_mass=mass, **kwargs)

    def point_stiffness(self) -> float:
        """Stiffness of one sample point [N/m]."""
        # The blade's stiffness is shared out evenly. With all points on the ice they add back up to the total.
        return self.stiffness / self.stations

    def point_damping(self) -> float:
        """Damping of one sample point [N s/m]."""
        # Damping is the "shock absorber" that stops the spring bouncing.
        # 2 x sqrt(k x m) is "critical" damping: the least that stops the bounce with no overshoot.
        # 0.7 of that settles quickly with a very small overshoot, a common choice.
        c = 2 * 0.7 * math.sqrt(self.stiffness * self.damping_mass) if self.damping is None else self.damping
        return c / self.stations  # shared out between the points, like the stiffness


class BladeContact:
    """Reference implementation of the contact force in PyTorch."""

    def __init__(self, cfg: BladeContactCfg, device: str = "cpu", dtype: torch.dtype = torch.float32):
        self.cfg = cfg
        # Sample points along the blade, in the blade's own frame:
        #   x runs along the blade (+x is the toe), y is sideways, z is up, and (0, 0, 0) is the middle of the edge.
        # Example with 9 stations on a 0.25 m blade: x = -0.12, -0.09, ..., +0.09, +0.12 m.
        # (+-0.48 instead of +-0.5 keeps the end points just inside the tips.)
        x = torch.linspace(-0.48, 0.48, cfg.stations, device=device, dtype=dtype) * cfg.length
        # A blade is thin, so all points sit on one line: y = 0 and z = 0.
        self.points = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], -1)
        self.k = cfg.point_stiffness()  # spring strength of each point
        self.c = cfg.point_damping()  # shock absorber strength of each point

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

        # --- Step 1: where is each sample point in the world? ---
        # Turn each point by the blade's rotation, then move it to the blade's position.
        # (``unsqueeze(-2)`` adds a "points" axis so one blade position lines up with all its points.)
        p = pos.unsqueeze(-2) + self.points @ rot.transpose(-1, -2)

        # --- Step 2: how fast is each point moving? ---
        # r is the arrow from the body's centre to the point. A spinning body moves its far points faster:
        #   point speed = body speed + spin x r     (x is the cross product)
        # Example: spin 1 rad/s about "up" and a point 0.12 m ahead -> that point moves sideways at 0.12 m/s.
        r = p - ref.unsqueeze(-2)
        v = lin_vel.unsqueeze(-2) + torch.linalg.cross(ang_vel.unsqueeze(-2).expand_as(r), r)

        # --- Step 3: how deep is each point, and which way is up? ---
        depth, n = surface(p)
        vn = (v * n).sum(-1)  # speed along "up": positive = rising out of the ice, negative = sinking in

        # --- Step 4: support, a spring plus a shock absorber ---
        #   k x depth   : the deeper a point sinks, the harder the ice pushes back up
        #   - c x vn    : push harder while sinking, softer while rising, so it does not bounce
        #   clamp(0)    : ice can push but never pull a point down
        #   depth > 0   : points in the air get no force at all
        # Example at rest: 8.29 N of weight shared by 9 points = 0.92 N each, which sinks each point
        # 0.92 / (4143 / 9) = 2 mm.
        fn = torch.where(depth > 0, (self.k * depth - self.c * vn).clamp(min=0), torch.zeros_like(depth))

        # --- Step 5: find "along the blade" (t) and "across the blade" (lat), both flat on the ice ---
        fwd = rot[..., :, 0].unsqueeze(-2)  # the blade's forward arrow (first column of its rotation)
        # If the blade tips toe-down, fwd points a bit into the ice. Remove that "up" part so t lies on the ice.
        t = fwd - (fwd * n).sum(-1, keepdim=True) * n
        # Make t one unit long. ``clamp`` avoids dividing by zero if the blade points straight down.
        t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        lat = torch.linalg.cross(n, t)  # "up" cross "forward" = "left": the sideways arrow

        # --- Step 6: split each point's speed into "along" and "across" ---
        vt, vl = (v * t).sum(-1), (v * lat).sum(-1)

        # --- Step 7 and 8: friction along (glide) and across (grip) ---
        # Friction = coefficient x how hard the point presses (fn). The minus sign makes it oppose the motion.
        # tanh(speed / slip_speed) is a smooth switch: about 1 when sliding, fading to 0 near zero speed.
        # Without it, friction would flip direction every step near zero speed and the blade would buzz.
        # Example along the blade at 2 m/s: tanh(2 / 0.05) = 1, so each point gets 0.01 x 0.92 = 0.009 N of drag.
        ft = -c.glide_friction * fn * torch.tanh(vt / c.slip_speed)
        fl = -c.grip * fn * torch.tanh(vl / c.slip_speed)

        # --- Step 9: one arrow per point: up part + along part + across part ---
        f = fn.unsqueeze(-1) * n + ft.unsqueeze(-1) * t + fl.unsqueeze(-1) * lat

        # --- Step 10: add up all points ---
        # force moves the blade. torque turns it: a push far from the centre twists more (r x f, "lever arm").
        force, torque = f.sum(-2), torch.linalg.cross(r, f).sum(-2)

        # --- Step 11: extra numbers for checks and tests ---
        info = {"load": fn.sum(-1)}  # how hard the ice holds the blade up, in newtons
        if detail:
            # Friction power is always <= 0: friction only ever takes energy away. A test checks this.
            info["friction_power"] = (ft * vt + fl * vl).sum(-1)
            # Energy stored in the squashed ice spring, 1/2 k x depth^2. Needed for the energy tests.
            info["spring_energy"] = 0.5 * self.k * (depth.clamp(min=0) ** 2).sum(-1)
        return force, torque, info
