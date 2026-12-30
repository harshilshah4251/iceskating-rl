"""Test scenes: one blade carrying a small mass on flat ice, integrated with semi-implicit Euler.

These scenes do not use MuJoCo. They move the blade with a tiny hand-written simulator, so a test of the force law
cannot be fooled by MuJoCo. Each step:

    speed    += time step x (force / mass + gravity)     (update the speed first...)
    position += time step x speed                        (...then move with the NEW speed)

Using the new speed for the move is called "semi-implicit Euler". It keeps springs stable at our step size.
"""

import math

import torch

from skatelab.physics import BladeContact, flat

G, MASS, INERTIA = 9.81, 0.821, 0.004
"""The Microduck's whole mass on one blade."""
D = torch.float64  # double precision, so 2 mm sink depths are exact enough for the tests


def rotz(a):
    # Rotation by angle a (radians) about the vertical axis.
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=D)


def expmap(w):
    # The rotation you get by spinning at w for one unit of time (Rodrigues' formula). Used to turn the blade.
    a = float(w.norm())
    if a < 1e-12:
        return torch.eye(3, dtype=D)
    x, y, z = (w / a).tolist()
    k = torch.tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=D)
    return torch.eye(3, dtype=D) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def drop(cfg, mass, duration=1.0, dt=0.005):
    """Set a level blade carrying ``mass`` on the ice at rest. Returns its depth below the ice at each step."""
    # Only up-and-down motion: used to check the sink depth and that the blade settles without a big bounce.
    blade = BladeContact(cfg, dtype=D)
    rot = torch.eye(3, dtype=D)
    p = torch.zeros(3, dtype=D)
    v = torch.zeros(3, dtype=D)
    w = torch.zeros(3, dtype=D)
    depths = []
    for _ in range(round(duration / dt)):
        f, _, _ = blade(p, rot, v, w, p, flat())
        v = v + dt * (f / mass + torch.tensor([0, 0, -G], dtype=D))
        p = p + dt * v
        depths.append(-float(p[2]))
    return torch.tensor(depths)


def glide(cfg, v0, duration, yaw=0.0, dt=0.005):
    """Roll and pitch are held; yaw is free. Rows: time, x, y, vx, vy, yaw rate, energy."""
    blade = BladeContact(cfg, dtype=D)
    surface = flat()
    rot = rotz(yaw)
    up = torch.tensor([0.0, 0.0, 1.0], dtype=D)
    # Start settled: each point sinks weight / (point stiffness x number of points).
    p = torch.tensor([0.0, 0.0, -MASS * G / (blade.k * len(blade.points))], dtype=D)
    v = torch.tensor([v0[0], v0[1], 0.0], dtype=D)
    w = torch.zeros(3, dtype=D)
    rows = []
    for i in range(round(duration / dt)):
        f, tq, info = blade(p, rot, v, w, p, surface, detail=True)
        # Total energy = moving + spinning + height + squashed ice. Friction may only make it go down.
        energy = 0.5 * MASS * v @ v + 0.5 * INERTIA * w @ w + MASS * G * p[2] + info["spring_energy"]
        rows.append([i * dt, float(p[0]), float(p[1]), float(v[0]), float(v[1]), float(w[2]), float(energy)])
        v = v + dt * (f / MASS + torch.tensor([0, 0, -G], dtype=D))
        w = w + dt * tq / INERTIA
        w = (w @ up) * up  # keep only the spin about "up", so the blade stays level
        p = p + dt * v
        rot = expmap(dt * w) @ rot
    return torch.tensor(rows)
