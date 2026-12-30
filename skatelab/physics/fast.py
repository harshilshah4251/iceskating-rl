"""The same blade-ice force as :mod:`skatelab.physics.contact`, compiled with Numba, for flat ice only.

Why a second copy: the PyTorch version is clear and works on many blades at once, but for 2 blades of 9 points each
almost all its time goes into the fixed cost of each PyTorch call, not the maths (6.1 of 6.7 ms per decision). Even
plain NumPy pays about 10 microseconds per call, and the force needs about 15 calls. Numba compiles the plain loops
below into machine code once, the first time they run, so the whole force costs a few microseconds.

``tests/test_fast.py`` checks it gives the same answers as the PyTorch reference, the way SkiLab checks its fast GPU
kernel against its PyTorch reference.
"""

from __future__ import annotations

import math

import numba
import numpy as np

from .contact import BladeContactCfg


@numba.njit(cache=True)  # compile to machine code; cache=True keeps the compiled code on disk between runs
def _force(points, k, c, glide, grip, slip, pos, rot, lin, ang, ref, out_f, out_t):
    # The same steps as BladeContact.__call__, written as loops over blades (b) and sample points (p).
    for b in range(pos.shape[0]):
        # Step 5 first: "along" t = the blade's forward arrow, flattened onto the ice; "across" lat = up x t.
        tx, ty = rot[b, 0, 0], rot[b, 1, 0]
        norm = max(math.sqrt(tx * tx + ty * ty), 1e-6)
        tx, ty = tx / norm, ty / norm
        lx, ly = -ty, tx
        fx = fy = fz = mx = my = mz = 0.0
        for p in range(points.shape[0]):
            # Step 1: where the point is in the world.
            px = pos[b, 0] + rot[b, 0, 0] * points[p, 0] + rot[b, 0, 1] * points[p, 1] + rot[b, 0, 2] * points[p, 2]
            py = pos[b, 1] + rot[b, 1, 0] * points[p, 0] + rot[b, 1, 1] * points[p, 1] + rot[b, 1, 2] * points[p, 2]
            pz = pos[b, 2] + rot[b, 2, 0] * points[p, 0] + rot[b, 2, 1] * points[p, 1] + rot[b, 2, 2] * points[p, 2]
            depth = -pz  # Step 3, flat ice: depth below z = 0
            if depth <= 0.0:
                continue  # in the air: no force
            # Step 2: the point's speed = body speed + spin x (arrow from the centre of mass to the point).
            rx, ry, rz = px - ref[b, 0], py - ref[b, 1], pz - ref[b, 2]
            vx = lin[b, 0] + ang[b, 1] * rz - ang[b, 2] * ry
            vy = lin[b, 1] + ang[b, 2] * rx - ang[b, 0] * rz
            vz = lin[b, 2] + ang[b, 0] * ry - ang[b, 1] * rx
            # Step 4: support, a spring plus a shock absorber that never pulls.
            fn = max(k * depth - c * vz, 0.0)
            # Steps 6-8: friction along (glide) and across (grip), with the smooth tanh switch.
            ft = -glide * fn * math.tanh((vx * tx + vy * ty) / slip)
            fl = -grip * fn * math.tanh((vx * lx + vy * ly) / slip)
            # Step 9: this point's force arrow.
            gx, gy, gz = ft * tx + fl * lx, ft * ty + fl * ly, fn
            # Step 10: add it to the blade's total force and twist (r x f).
            fx += gx
            fy += gy
            fz += gz
            mx += ry * gz - rz * gy
            my += rz * gx - rx * gz
            mz += rx * gy - ry * gx
        out_f[b, 0], out_f[b, 1], out_f[b, 2] = fx, fy, fz
        out_t[b, 0], out_t[b, 1], out_t[b, 2] = mx, my, mz


class FastBladeContact:
    """Blade-ice force on flat ice (top at z = 0, up = +z). Same inputs and outputs as ``BladeContact``, compiled."""

    def __init__(self, cfg: BladeContactCfg):
        self.cfg = cfg
        x = np.linspace(-0.48, 0.48, cfg.stations) * cfg.length  # the same sample points as the reference
        self.points = np.stack([x, np.zeros_like(x), np.zeros_like(x)], -1)  # (P, 3) in the blade's frame
        self.k = cfg.point_stiffness()
        self.c = cfg.point_damping()

    def __call__(self, pos, rot, lin_vel, ang_vel, ref):
        """Arrays for B blades: pos, lin_vel, ang_vel, ref (B, 3); rot (B, 3, 3). Returns force and torque (B, 3)."""
        c = self.cfg
        force, torque = np.zeros((len(pos), 3)), np.zeros((len(pos), 3))
        _force(self.points, self.k, self.c, c.glide_friction, c.grip, c.slip_speed,
               np.ascontiguousarray(pos, dtype=np.float64), np.ascontiguousarray(rot, dtype=np.float64),
               np.ascontiguousarray(lin_vel, dtype=np.float64), np.ascontiguousarray(ang_vel, dtype=np.float64),
               np.ascontiguousarray(ref, dtype=np.float64), force, torque)
        return force, torque
