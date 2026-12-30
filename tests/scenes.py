"""Test scenes: one blade carrying a small mass on flat ice, integrated with semi-implicit Euler."""

import math

import torch

from skatelab.physics import BladeContact, flat

G, MASS, INERTIA = 9.81, 0.821, 0.004
"""The Microduck's whole mass on one blade."""
D = torch.float64


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=D)


def expmap(w):
    a = float(w.norm())
    if a < 1e-12:
        return torch.eye(3, dtype=D)
    x, y, z = (w / a).tolist()
    k = torch.tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=D)
    return torch.eye(3, dtype=D) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def drop(cfg, mass, duration=1.0, dt=0.005):
    """Set a level blade carrying ``mass`` on the ice at rest. Returns its depth below the ice at each step."""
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
    p = torch.tensor([0.0, 0.0, -MASS * G / (blade.k * len(blade.points))], dtype=D)
    v = torch.tensor([v0[0], v0[1], 0.0], dtype=D)
    w = torch.zeros(3, dtype=D)
    rows = []
    for i in range(round(duration / dt)):
        f, tq, info = blade(p, rot, v, w, p, surface, detail=True)
        energy = 0.5 * MASS * v @ v + 0.5 * INERTIA * w @ w + MASS * G * p[2] + info["spring_energy"]
        rows.append([i * dt, float(p[0]), float(p[1]), float(v[0]), float(v[1]), float(w[2]), float(energy)])
        v = v + dt * (f / MASS + torch.tensor([0, 0, -G], dtype=D))
        w = w + dt * tq / INERTIA
        w = (w @ up) * up
        p = p + dt * v
        rot = expmap(dt * w) @ rot
    return torch.tensor(rows)
