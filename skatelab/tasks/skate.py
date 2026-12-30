"""Glide and push: the next two tasks after stand. Both reuse stand's inputs, actions and falls.

    stand   stay up on still ice                         (skatelab/tasks/stand.py)
    glide   start moving at 0.5-1.5 m/s; stay up, keep going straight, do not brake
    push    start almost still; make your own forward speed, and glide on one blade between pushes

The inputs stay the same 51 numbers in all three, so each task can start from the policy trained on the one before.
"Forward" means along the rink's long side, +x, which is where every try starts facing.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .stand import StandCfg, StandEnv


@dataclass(frozen=True)
class GlideCfg(StandCfg):
    start_speed: tuple[float, float] = (0.5, 1.5)
    """Forward speed at the start of a try, drawn at random [m/s]."""
    own_heading: bool = False
    """Measure "forward" and "sideways" along the duck's own heading, not the rink's x and y. Off only for old runs:
    with it off, a duck that turns is paid less for gliding straight ahead and fined for "sliding sideways"."""


@dataclass(frozen=True)
class PushCfg(StandCfg):
    start_speed: tuple[float, float] = (0.0, 0.3)
    """Forward speed at the start of a try, drawn at random [m/s]. Almost still: the duck must make its own speed."""
    target_speed: float = 0.6
    """Speed that earns the full forward reward [m/s]."""
    one_blade_share: float = 0.75
    """A "glide on one blade" means one blade carries at least this share of the weight."""
    own_heading: bool = False
    """As for glide: measure "forward" and "sideways" along the duck's own heading."""
    stroke: bool = False
    """Reward a real stroke: lift a foot, keep it up, put it down, take turns, glide on the other blade.
    Off only for older runs, which rewarded one blade carrying 75% of the weight instead."""


class _MovingEnv(StandEnv):
    """Stand, plus a forward start speed and a way to read each blade's load."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blade_ids = [self.model.body(b).id for b in self.skater.blades]

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        # qvel[0] is the trunk's forward speed. Every joint below the trunk starts still, so the whole duck slides.
        self.data.qvel[0] = self.np_random.uniform(*self.cfg.start_speed)
        return self._obs(), info

    def heading(self) -> tuple[float, float]:
        """The duck's forward direction on the ice, as a unit arrow (x, y): its trunk's forward arrow, flattened."""
        r = self._trunk_rot()
        hx, hy = r[0, 0], r[1, 0]
        norm = max((hx * hx + hy * hy) ** 0.5, 1e-6)
        return hx / norm, hy / norm

    def forward_speed(self) -> float:
        vx, vy = self.data.qvel[0], self.data.qvel[1]
        if not self.cfg.own_heading:
            return float(vx)  # old runs: speed along the rink's +x [m/s]
        hx, hy = self.heading()
        return float(vx * hx + vy * hy)  # speed along the way the duck faces [m/s]

    def sideways_speed(self) -> float:
        vx, vy = self.data.qvel[0], self.data.qvel[1]
        if not self.cfg.own_heading:
            return float(vy)  # old runs: speed along the rink's y [m/s]
        hx, hy = self.heading()
        return float(-vx * hy + vy * hx)  # speed to the duck's left [m/s]: a skid, not gliding where it faces

    def blade_loads(self) -> np.ndarray:
        # The up force BladeForce put on each blade on the last physics step [N].
        return np.array([self.data.xfrc_applied[i, 2] for i in self.blade_ids])


class GlideEnv(_MovingEnv):
    """Start gliding; stay up, go straight, do not brake."""

    # Same as stand, plus forward and sideways terms. Pose counts less: gliding may need a lower stance.
    WEIGHTS = {**StandEnv.WEIGHTS, "pose": 0.3, "forward": 1.0, "sideways": -1.0}

    def __init__(self, cfg: GlideCfg | None = None):
        super().__init__(cfg or GlideCfg())

    def _task_terms(self) -> dict[str, float]:
        return {
            # 1 at 0.5 m/s or faster forward, 0 when stopped, negative when going backward.
            # Ice friction slows a coasting duck by only 0.1 m/s each second, so braking is what loses this.
            "forward": float(np.clip(self.forward_speed() / 0.5, -1.0, 1.0)),
            # Sliding sideways means it is turning or skidding instead of going straight. Speed squared [m^2/s^2].
            "sideways": self.sideways_speed() ** 2,
        }


class PushEnv(_MovingEnv):
    """Start almost still; push to make speed, glide on one blade between pushes."""

    # Forward speed is now the main goal (weight 2). Pose counts little: strokes move the legs a lot.
    WEIGHTS = {**StandEnv.WEIGHTS, "pose": 0.2, "forward": 2.0, "one_blade_glide": 0.5, "sideways": -1.0}

    # Stroke version: the weight-share glide is replaced by rewards shaped like a real stroke (see _stroke_terms).
    STROKE_WEIGHTS = {
        **StandEnv.WEIGHTS, "pose": 0.2, "forward": 2.0, "sideways": -1.0,
        "real_glide": 1.0, "lift_time": 5.0, "clearance": 0.5, "hop": -1.0,
    }

    def __init__(self, cfg: PushCfg | None = None):
        super().__init__(cfg or PushCfg())
        if self.cfg.stroke:
            self.WEIGHTS = self.STROKE_WEIGHTS  # this duck's weights; the class default stays for older runs
        self._air = np.zeros(2)  # how long each blade has been off the ice [s]
        self._lift_ok = np.zeros(2, dtype=bool)  # did this blade's lift take turns with the other foot?
        self._last_lifted = -1  # which blade lifted most recently: 0 left, 1 right, -1 none yet

    def reset(self, *, seed=None, options=None):
        self._air[:] = 0.0
        self._lift_ok[:] = False
        self._last_lifted = -1
        return super().reset(seed=seed, options=options)

    def lifted(self) -> np.ndarray:
        """Which blades are off the ice: none of their sample points is under the ice, so the ice pushes 0 N."""
        return self.blade_loads() < 1e-9

    def one_blade_glide(self) -> bool:
        loads = self.blade_loads()
        total = loads.sum()
        # One blade carries most of the weight AND the duck is moving: a real glide, not standing on one foot.
        return bool(total > 0 and loads.max() / total >= self.cfg.one_blade_share and self.forward_speed() > 0.2)

    def real_glide(self) -> bool:
        """Gliding on one blade with the other foot lifted off the ice, while moving: the glide of a real stroke."""
        return bool(self.lifted().sum() == 1 and self.forward_speed() > 0.2)

    def _stroke_terms(self) -> dict[str, float]:
        # A real stroke: push one blade out, LIFT it, swing it back, set it down and glide on it while the other pushes.
        lifted, dt = self.lifted(), self.cfg.control_dt
        lift_time = 0.0
        for i in range(2):
            if lifted[i] and self._air[i] == 0.0:
                # Lift-off. It counts only if it takes turns with the other foot (left, right, left, ...).
                self._lift_ok[i] = self._last_lifted != i
                self._last_lifted = i
            if lifted[i]:
                self._air[i] += dt
            elif self._air[i] > 0.0:
                # Touch-down: pay for how long the foot was up, minus 0.2 s. So a quick flick costs a little and a
                # proper 0.6 s recovery earns 0.4 (x weight 5 = 2). Capped at 1 s. This copies the "feet air time"
                # reward of legged-robot RL. Same foot twice in a row earns nothing.
                if self._lift_ok[i]:
                    lift_time += min(self._air[i], 1.0) - 0.2
                self._air[i] = 0.0
        heights = np.array([self.data.xpos[b][2] for b in self.blade_ids])
        # Glide and clearance pay only while the lifted foot's lift took turns with the other foot. Without this, the
        # first stroke policy lifted the left foot 45 times out of 46 and pushed like a scooter, because these two
        # terms paid on every decision with any foot up.
        turns = lifted & self._lift_ok
        return {
            "real_glide": 1.0 if self.real_glide() and turns.any() else 0.0,
            "lift_time": lift_time,
            # 1 per decision a lifted blade is 1-6 cm above the ice: a clean lift, not a scrape or a kick.
            "clearance": float(np.sum(turns & (heights > 0.01) & (heights < 0.06))),
            # Both blades off the ice: a hop, not skating.
            "hop": 1.0 if lifted.all() else 0.0,
        }

    def _task_terms(self) -> dict[str, float]:
        if self.cfg.stroke:
            return {
                "forward": float(np.clip(self.forward_speed() / self.cfg.target_speed, -1.0, 1.0)),
                "sideways": self.sideways_speed() ** 2,
                **self._stroke_terms(),
            }
        return {
            # 1 at the target speed or faster; 0 when still; -1 when going backward as fast.
            # Example: 0.3 m/s with a 0.6 m/s target -> 0.5.
            "forward": float(np.clip(self.forward_speed() / self.cfg.target_speed, -1.0, 1.0)),
            # The glide reward: 1 on each decision spent gliding on one blade, else 0.
            "one_blade_glide": 1.0 if self.one_blade_glide() else 0.0,
            "sideways": self.sideways_speed() ** 2,
        }


TASKS = {"stand": StandEnv, "glide": GlideEnv, "push": PushEnv}
"""Task name -> environment class, for the training and scoring scripts."""

CFGS = {"stand": StandCfg, "glide": GlideCfg, "push": PushCfg}
"""Task name -> settings class."""

RUNS = Path(__file__).resolve().parents[2] / "runs"


def make_task(name: str, **settings):
    """The task ``name`` with some settings changed, e.g. ``make_task("push", hold_head=True)``."""
    return TASKS[name](CFGS[name](**settings))


def run_settings(run: str) -> dict:
    """The task settings a training run used, saved in runs/<run>/task.json. Older runs have none: defaults."""
    path = RUNS / run / "task.json"
    return json.loads(path.read_text())["settings"] if path.exists() else {}
