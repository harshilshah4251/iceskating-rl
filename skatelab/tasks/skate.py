"""Glide and push: the next two tasks after stand. Both reuse stand's inputs, actions and falls.

    stand   stay up on still ice                         (skatelab/tasks/stand.py)
    glide   start moving at 0.5-1.5 m/s; stay up, keep going straight, do not brake
    push    start almost still; make your own forward speed, and glide on one blade between pushes

The inputs stay the same 51 numbers in all three, so each task can start from the policy trained on the one before.
"Forward" means along the rink's long side, +x, which is where every try starts facing.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

from .mirror import mirror_maps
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
    gait_period: float = 0.0
    """One full stroke cycle, a left glide then a right glide [s]. Above 0 the duck sees a clock and is paid for
    following it (see _gait_terms); the stroke terms are not used then. A long period (6 s) teaches a one-leg glide
    on each side; a short one (1 s) is a stroke beat."""
    one_side: bool = False
    """Clock version: the policy only ever learns the right-glide half. In the left-glide half its inputs and actions
    are mirrored, so a skill learned on one side works the same on the other. Earlier runs learned one side only."""
    lift_window: float = 0.5
    """Clock version: share of each half beat the free foot should be up. Larger means longer time in the air."""
    stop_after: tuple[float, float] = (0.0, 0.0)
    """Clock version: skate, then at a random time in this range [s] the command input turns to "stop" and the duck
    is paid for coming to rest. (0, 0) never stops."""
    still_weight: float = 4.0
    """Clock version, stop mode: pay for being still after the stop command."""
    lap_radius: float = 0.0
    """Clock version: skate laps of a circle this big around the rink centre [m]; 0 skates straight. The duck gets a
    steer input and is fined for heading error and for distance off the circle."""
    edge_weight: float = 0.0
    """Clock version: fine on a blade on the ice rolled past 20 deg (see the edge term)."""
    heading_weight: float = 1.0
    """Clock version: fine on drifting off the start heading."""
    thrust_weight: float = 0.0
    """Clock version: pay for the ice pushing the duck forward (see the thrust term)."""
    stroke_min_speed: float = 0.0
    """Clock version: forward speed [m/s] at which stroke pay is full; below it, pay shrinks to 0 at standstill."""
    action_filter: float = 0.0
    """Share of the last action kept in each new one, 0-1. 0.5 halves every jump; the policy cannot buzz the legs."""
    smooth_weight: float = 0.05
    """Clock version: fine on jerky actions (the action_rate term). Larger makes the legs move more smoothly."""
    forward_weight: float = 2.0
    """Clock version: how much forward speed counts. Lower while the duck first learns to glide on one leg."""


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

    def forward_ice_force(self) -> float:
        """Sum of the ice's push on both blades along the duck's heading [N]. Positive speeds the duck up."""
        hx, hy = self.heading()
        return float(sum(self.data.xfrc_applied[i, 0] * hx + self.data.xfrc_applied[i, 1] * hy for i in self.blade_ids))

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

    # Clock version: glide on one blade while the other foot lifts on the clock's beat (see _gait_terms).
    # A lift on the beat must pay more than standing on two feet, or a duck that fears falls never lifts.
    GAIT_WEIGHTS = {
        **StandEnv.WEIGHTS, "pose": 0.05, "forward": 2.0, "sideways": -1.0,
        "stance": 1.0, "lift_height": 1.0, "swing": 2.0, "off_beat": -0.5, "clearance": 0.5, "hop": -1.0,
        "heading": -1.0, "flicker": -1.0, "thrust": 0.0, "edge": 0.0, "track": -1.0, "still": 4.0,
    }

    def __init__(self, cfg: PushCfg | None = None):
        super().__init__(cfg or PushCfg())
        if self.cfg.stroke:
            self.WEIGHTS = self.STROKE_WEIGHTS  # this duck's weights; the class default stays for older runs
        if self.cfg.gait_period > 0:
            self.WEIGHTS = {**self.GAIT_WEIGHTS, "forward": self.cfg.forward_weight, "thrust": self.cfg.thrust_weight,
                            "heading": -self.cfg.heading_weight, "edge": -self.cfg.edge_weight,
                            "still": self.cfg.still_weight,
                            "action_rate": -self.cfg.smooth_weight}
            # plus the clock (sin, cos of the stroke phase), and in lap mode the steer input (sin, cos of heading error)
            n = self.observation_space.shape[0] + 2 + (2 if self.cfg.lap_radius > 0 else 0)
            n += 1 if self.cfg.stop_after[1] > 0 else 0  # plus the skate/stop command
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)
        self._phase0 = 0.0  # where in the stroke cycle this try starts, 0-1
        self._rest_height = np.zeros(2)
        self._t_stop = math.inf  # stop mode: when this try's stop command comes [s]
        self._heading0 = (1.0, 0.0)
        self._half, self._lifts_this_half = -1, 0  # which half beat we are in, and free-foot lift-offs in it
        self._was_lifted = np.zeros(2, dtype=bool)
        self._air = np.zeros(2)  # how long each blade has been off the ice [s]
        self._lift_ok = np.zeros(2, dtype=bool)  # did this blade's lift take turns with the other foot?
        self._last_lifted = -1  # which blade lifted most recently: 0 left, 1 right, -1 none yet
        self._maps = mirror_maps(self) if self.cfg.one_side else None

    def _mirrored(self) -> bool:
        """One-side mode: in the left-glide half the policy sees and acts in the mirror world, as if gliding right."""
        return self._maps is not None and self.phase() < 0.5

    def step(self, action):
        if self._mirrored():  # the policy's action is for the mirror duck: flip it back to the real legs
            _, _, act_perm, act_sign = self._maps
            action = np.asarray(action, dtype=np.float64)[act_perm] * act_sign
        if self.cfg.action_filter > 0:
            # Low-pass filter: blend the new action with the last one, so the motor targets cannot buzz.
            a = self.cfg.action_filter
            action = a * self.last_action + (1 - a) * np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        return super().step(action)

    def reset(self, *, seed=None, options=None):
        self._air[:] = 0.0
        self._lift_ok[:] = False
        self._last_lifted = -1
        _, info = super().reset(seed=seed, options=options)
        self._phase0 = self.np_random.uniform()  # a random start beat, so both feet start equally often
        self._rest_height = np.array([self.data.xpos[b][2] for b in self.blade_ids])  # blade heights when standing
        if self.cfg.lap_radius > 0:
            # Start on the lap circle (centre = rink centre), at its bottom point, facing along it (counter-clockwise).
            self.data.qpos[0:2] = (0.0, -self.cfg.lap_radius)
            mujoco.mj_forward(self.model, self.data)
            self._rest_height = np.array([self.data.xpos[b][2] for b in self.blade_ids])
        self._heading0 = self.heading()
        self._half, self._lifts_this_half = -1, 0
        self._was_lifted = np.zeros(2, dtype=bool)
        lo, hi = self.cfg.stop_after
        self._t_stop = self.np_random.uniform(lo, hi) if hi > 0 else math.inf
        return self._obs(), info

    def stopping(self) -> bool:
        """Stop mode: True once the try passes its stop time; the duck must then come to rest."""
        return self.data.time >= self._t_stop

    def lap_error(self) -> tuple[float, float]:
        """Lap mode: (heading error to the lap command [rad], distance outside the lap circle [m]).

        The command is the circle's tangent (counter-clockwise), turned inward by atan(2 x distance outside), so a
        duck 0.5 m outside is steered 45 deg inward. Positive error means turn left."""
        x, y = self.data.qpos[0], self.data.qpos[1]
        out = math.hypot(x, y) - self.cfg.lap_radius
        command = math.atan2(y, x) + math.pi / 2 + math.atan(2.0 * out)
        hx, hy = self.heading()
        return math.remainder(command - math.atan2(hy, hx), 2 * math.pi), out

    def phase(self) -> float:
        """Where the stroke clock is, 0-1. 0-0.5: glide on the left blade; 0.5-1: glide on the right blade."""
        return (self.steps * self.cfg.control_dt / self.cfg.gait_period + self._phase0) % 1.0

    def _obs(self) -> np.ndarray:
        obs = super()._obs()
        if self.cfg.gait_period <= 0:
            return obs
        angle = 2 * np.pi * self.phase()  # the clock as a point on a circle, so 0.99 and 0.01 look close
        obs = np.concatenate([obs, [np.sin(angle), np.cos(angle)]]).astype(np.float32)
        if self.cfg.lap_radius > 0:  # which way to steer: sin and cos of the heading error
            err, _ = self.lap_error()
            obs = np.concatenate([obs, [math.sin(err), math.cos(err)]]).astype(np.float32)
        if self.cfg.stop_after[1] > 0:  # the command: 1 skate, 0 stop
            obs = np.concatenate([obs, [0.0 if self.stopping() else 1.0]]).astype(np.float32)
        if self._mirrored():
            obs_perm, obs_sign, _, _ = self._maps
            obs = (obs[obs_perm] * obs_sign).astype(np.float32)
        return obs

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

    def _gait_terms(self) -> dict[str, float]:
        # Each half cycle one blade glides (the stance foot) and the other strokes (the swing foot): it pushes on the
        # ice, lifts in the middle half of the beat, and sets down to glide next. Example, 1 s cycle at phase 0.3:
        # the left blade glides, and the right foot is 0.6 of the way through its beat, so it should be up.
        phase = self.phase()
        stance = 0 if phase < 0.5 else 1
        swing = 1 - stance
        beat = (phase % 0.5) * 2  # 0-1 through this half cycle
        w = self.cfg.lift_window
        want_up = (1 - w) / 2 <= beat < (1 + w) / 2
        lifted = self.lifted()
        # A second lift-off of the free foot in the same half beat is a flicker: it tapped down and up again.
        half = int((self.steps * self.cfg.control_dt / self.cfg.gait_period + self._phase0) * 2)
        if half != self._half:
            self._half, self._lifts_this_half = half, 0
        lift_off = lifted[swing] and not self._was_lifted[swing]
        self._lifts_this_half += int(lift_off)
        self._was_lifted = lifted.copy()
        height = self.data.xpos[self.blade_ids[swing]][2]
        loads = self.blade_loads()
        share = loads[stance] / loads.sum() if loads.sum() > 0 else 0.0
        rise = height - self._rest_height[swing]
        # Stroke pay scales with forward speed, so marching in place earns nothing. Example: 0.25 m/s with a 0.5 m/s
        # gate pays half. The first from-still run lifted its feet 55% of the time but moved only 0.17 m/s.
        m = self.cfg.stroke_min_speed
        go = float(np.clip(self.forward_speed() / m, 0.0, 1.0)) if m > 0 else 1.0
        return {
            # Smooth pay, so a half weight shift already earns something: 0 with even weight, 1 all on the glide blade.
            # Paid only while the free foot should be up: in the push part of the beat the pushing blade must carry
            # weight, or it cannot push.
            "stance": go * float(np.clip(2 * share - 1, 0.0, 1.0)) if want_up or self.cfg.thrust_weight == 0 else 0.0,
            # Net forward push of the ice on both blades: 1 at 0.05 g forward (0.5 m/s gained per second). This pays
            # the push itself; the earlier stroke policies kept speed but never built it.
            "thrust": float(np.clip(self.forward_ice_force() / (0.05 * loads.sum()), -1.0, 1.0)) if loads.sum() > 0 else 0.0,
            # Smooth pay for raising the free foot when the beat says up: 0 at rest, 1 at 3 cm or more.
            # Only while nearly upright, so tipping over (which also raises a foot) earns nothing.
            "lift_height": go * float(np.clip(rise / 0.03, 0.0, 1.0)) if want_up and self.tilt() < 0.35 else 0.0,
            "swing": go if want_up and lifted[swing] else 0.0,  # the free foot is up when the beat says so
            "off_beat": 1.0 if not want_up and lifted[swing] else 0.0,  # lifted when it should be down
            "clearance": go if want_up and lifted[swing] and 0.01 < height < 0.06 else 0.0,  # a clean 1-6 cm lift
            "hop": 1.0 if lifted.all() else 0.0,  # both blades off the ice: a hop, not skating
            "flicker": 1.0 if lift_off and self._lifts_this_half > 1 else 0.0,
            # Blade on the ice rolled past 20 deg: 1 per 10 deg more. Near 30 deg the wide foot hits the ice, which
            # ended every from-still try that fell.
            "edge": float(sum(max(0.0, math.degrees(math.acos(min(1.0, self.data.xmat[b][8]))) - 20.0) / 10.0
                              for i, b in enumerate(self.blade_ids) if not lifted[i])),
            # Drift from the start heading: 0 straight, 0.29 at 45 deg, 1 at 90 deg. Own-heading speed alone let it circle.
            # In lap mode the same fine is on the error to the lap command instead of the start heading.
            "heading": (1.0 - math.cos(self.lap_error()[0])) if self.cfg.lap_radius > 0 else
                       1.0 - (self.heading()[0] * self._heading0[0] + self.heading()[1] * self._heading0[1]),
            # Lap mode: metres off the lap circle.
            # Capped at 1 m, so a lost duck still earns more by staying up than by falling.
            "track": min(abs(self.lap_error()[1]), 1.0) if self.cfg.lap_radius > 0 else 0.0,
        }

    def _task_terms(self) -> dict[str, float]:
        if self.cfg.gait_period > 0:
            terms = {
                "forward": float(np.clip(self.forward_speed() / self.cfg.target_speed, -1.0, 1.0)),
                "sideways": self.sideways_speed() ** 2,
                **self._gait_terms(),
                "still": 0.0,
            }
            if self.stopping():
                # Stop command: no pay for speed or strokes; pay for being still, and fine a lifted foot (both blades
                # down to brake). "still" falls in a straight line with speed and goes negative above 1 m/s: 1 at
                # rest, 0 at 1 m/s, -0.5 at 1.5 m/s, so every bit of braking pays at any speed. Stop runs with a pay
                # that was flat above 0.4 m/s, then above 1 m/s, both ignored the command and sped up to 1.3 m/s.
                speed = math.hypot(self.data.qvel[0], self.data.qvel[1])
                for k in ("forward", "stance", "lift_height", "swing", "clearance", "thrust"):
                    terms[k] = 0.0
                terms["off_beat"] = float(self.lifted().any())
                terms["still"] = float(np.clip(1.0 - speed, -1.5, 1.0))
            return terms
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
