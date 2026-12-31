"""The stand task: stay upright on blades on still ice, and recover from small pushes.

How to read this file
---------------------
Reinforcement learning (RL) needs an "environment" with three things:

    observation  what the policy sees each step (tilt, spin, joint angles, ...)
    action       what the policy chooses each step (one target angle change per motor)
    reward       one number per step saying how good that step was

Gymnasium is the standard way to write this in Python. An environment has two methods:

    reset()      start a new try ("episode") and return the first observation
    step(a)      do action a for one control step, and return
                 (observation, reward, terminated, truncated, info)

    terminated   the try ended badly: the duck fell
    truncated    the try ran out of time (10 s) without falling

One control step here is 20 ms (50 decisions a second). The physics runs at 2 ms, so each control step runs
10 physics steps with the same motor targets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import gymnasium as gym
import mujoco
import numpy as np

from skatelab.robots import load_robot
from skatelab.sim import BladeForce, build_skater


@dataclass(frozen=True)
class StandCfg:
    """Task settings."""

    robot: str = "microduck"
    control_dt: float = 0.02
    """Time between policy decisions [s]."""
    episode_s: float = 10.0
    """Longest try [s]."""
    action_scale: float = 0.3
    """Largest change from the standing angle the policy can ask for, per joint [rad]."""
    max_tilt_deg: float = 60.0
    """The try ends as a fall when the trunk tilts past this [deg]."""
    joint_noise: float = 0.05
    """Random change to every standing joint angle at the start of a try [rad]."""
    start_spin: float = 0.3
    """Random trunk spin at the start of a try, up to this in each direction [rad/s]."""
    push_every_s: tuple[float, float] = (2.0, 4.0)
    """A random push comes every this many seconds [s]."""
    push_speed: float = 0.15
    """A push changes the trunk's speed by up to this, in each direction across the ice [m/s]."""
    hold_head: bool = False
    """Hold the robot's head joints (neck, head, mouth) at their standing angles; the policy drives only the rest.
    For the Microduck that leaves the 10 leg joints: 10 actions and 6 + 3 x 10 = 36 inputs instead of 15 and 51."""
    holder_height: float = 0.0
    """Gap between sole and blade edge [m]; 0 keeps the robot's own. With 10 mm the Microduck's wide foot touches the
    ice at a 16 deg lean, so a skating lean ended the try; 20 mm allows about 30 deg."""


class StandEnv(gym.Env):
    """The Microduck on blades must stay upright. A Gymnasium environment."""

    metadata = {"render_modes": []}

    def __init__(self, cfg: StandCfg | None = None):
        self.cfg = cfg or StandCfg()
        robot = load_robot(self.cfg.robot)
        if self.cfg.holder_height > 0:  # taller holder: the trunk stands higher by the same amount
            robot = replace(robot, holder_height=self.cfg.holder_height,
                            sole_height=robot.sole_height + self.cfg.holder_height - robot.holder_height)
        self.skater = build_skater(robot)
        m = self.model = self.skater.model
        self.data = mujoco.MjData(m)
        self.force = BladeForce(m, self.skater.blades, self.skater.blade_cfg)
        self.trunk = m.body(self.skater.name(self.skater.robot.root_body)).id
        self.substeps = round(self.cfg.control_dt / m.opt.timestep)  # physics steps per decision: 0.02 / 0.002 = 10
        self.max_steps = round(self.cfg.episode_s / self.cfg.control_dt)  # 10 / 0.02 = 500 decisions per try
        # Which motors the policy drives ("active"). Held motors keep their standing target and are not seen or chosen.
        # A smaller set of actions is easier to learn, and joints the policy does not drive cannot move for no reason.
        held = set(self.skater.robot.head_joints) if self.cfg.hold_head else set()
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)[len(self.skater.prefix):] for a in range(m.nu)]
        self.active = np.array([a for a in range(m.nu) if names[a] not in held])
        self.active_names = [names[a] for a in self.active]
        # Where each motor's joint sits in qpos (positions) and qvel (speeds): all motors, and the active ones.
        joints = m.actuator_trnid[:, 0]
        self.qpos_all_ids = m.jnt_qposadr[joints]
        self.qpos_ids = m.jnt_qposadr[joints[self.active]]
        self.qvel_ids = m.jnt_dofadr[joints[self.active]]
        # Body parts that must never touch the ice: anything with a collision shape (the blades have none).
        self.floor = m.geom("fall_floor").id
        n = len(self.active)  # number of motors the policy drives: 15, or 10 with hold_head
        # The policy outputs numbers between -1 and 1; we scale them to +-0.3 rad of joint change.
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n,), np.float32)
        # Observation: gravity in the trunk frame (3) + trunk spin (3) + joint angles (n) + joint speeds (n) + last action (n).
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (6 + 3 * n,), np.float32)
        self.last_action = np.zeros(n)
        self.steps = 0
        self.next_push = 0.0

    # --- What the policy sees ---

    def _trunk_rot(self) -> np.ndarray:
        return self.data.xmat[self.trunk].reshape(3, 3)  # columns: the trunk's forward, left and up arrows

    def _obs(self) -> np.ndarray:
        r = self._trunk_rot()
        # "Projected gravity": the down direction (0, 0, -1) seen from the trunk. Upright gives (0, 0, -1);
        # leaning forward moves weight into the first number. This is what a real IMU (tilt sensor) measures.
        gravity = r.T @ np.array([0.0, 0.0, -1.0])
        # Trunk spin, seen from the trunk. For a free joint, MuJoCo stores spin at qvel[3:6], already in the body frame.
        spin = self.data.qvel[3:6]
        joint_pos = self.data.qpos[self.qpos_ids] - self.skater.stand_qpos[self.qpos_ids]  # offset from standing
        joint_vel = self.data.qvel[self.qvel_ids] * 0.1  # scaled down so all inputs are about the same size
        return np.concatenate([gravity, spin, joint_pos, joint_vel, self.last_action]).astype(np.float32)

    def tilt(self) -> float:
        """Angle between the trunk's up arrow and true up [rad]."""
        return math.acos(max(-1.0, min(1.0, self._trunk_rot()[2, 2])))

    def _fell(self) -> bool:
        if self.tilt() > math.radians(self.cfg.max_tilt_deg):
            return True
        # Any contact with the hidden fall floor means some part other than a blade reached the ice.
        for k in range(self.data.ncon):
            c = self.data.contact[k]
            if self.floor in (c.geom1, c.geom2):
                return True
        return False

    # --- Gymnasium methods ---

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)  # sets self.np_random, a random generator we can repeat with the same seed
        rng, cfg = self.np_random, self.cfg
        mujoco.mj_resetData(self.model, self.data)
        d = self.data
        d.qpos[:] = self.skater.stand_qpos
        d.qpos[self.qpos_all_ids] += rng.uniform(-cfg.joint_noise, cfg.joint_noise, self.model.nu)  # every joint
        d.qvel[3:6] = rng.uniform(-cfg.start_spin, cfg.start_spin, 3)
        d.ctrl[:] = self.skater.stand_ctrl
        self.last_action = np.zeros(len(self.active))
        self.steps = 0
        self.next_push = rng.uniform(*cfg.push_every_s)
        mujoco.mj_forward(self.model, d)  # work out positions and forces for the new state
        return self._obs(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        d, cfg = self.data, self.cfg
        # Motor targets = standing angles + the policy's change. Held motors keep their standing angle.
        d.ctrl[:] = self.skater.stand_ctrl
        d.ctrl[self.active] += cfg.action_scale * action
        for _ in range(self.substeps):
            self.force.apply(d)
            mujoco.mj_step(self.model, d)
        # A random push: suddenly change the trunk's speed across the ice, like a bump from a friend.
        if d.time >= self.next_push:
            d.qvel[0:2] += self.np_random.uniform(-cfg.push_speed, cfg.push_speed, 2)
            self.next_push = d.time + self.np_random.uniform(*cfg.push_every_s)
        self.steps += 1

        fell = self._fell()
        reward, terms = self._reward(action, fell)
        self.last_action = action
        truncated = self.steps >= self.max_steps
        return self._obs(), reward, fell, truncated, {"terms": terms}

    # --- The reward ---

    def _reward(self, action, fell: bool):
        r = self._trunk_rot()
        joint_off = self.data.qpos[self.qpos_ids] - self.skater.stand_qpos[self.qpos_ids]
        terms = {
            # +1 for every step it is still up. Staying up longer earns more.
            "alive": 1.0,
            # 1 when perfectly upright, falling off fast with tilt: exp(-(1 - cos tilt) / 0.05).
            # Example: 10 deg tilt -> exp(-0.015 / 0.05) = 0.74;  30 deg -> exp(-0.134 / 0.05) = 0.07.
            "upright": math.exp(-(1.0 - r[2, 2]) / 0.05),
            # 1 in the standing pose, smaller as joints move away from it. Stops strange crouches.
            "pose": math.exp(-float(np.mean(joint_off**2)) / 0.3**2),
            # Penalties (counted with minus signs below):
            # jerky actions: big changes from the last action
            "action_rate": float(np.sum((action - self.last_action) ** 2)),
            # wobbling: trunk spin about the two tipping axes (not the turning axis)
            "wobble": float(np.sum(self.data.qvel[3:5] ** 2)),
            # falling: a big one-off penalty, so a fall is never worth it
            "fall": 1.0 if fell else 0.0,
        }
        terms.update(self._task_terms())  # extra terms from tasks built on this one (glide, push)
        return sum(self.WEIGHTS[k] * v for k, v in terms.items()), terms

    # How much each reward term counts. Tasks built on stand change or add to these.
    WEIGHTS = {"alive": 1.0, "upright": 1.0, "pose": 0.5, "action_rate": -0.05, "wobble": -0.05, "fall": -50.0}

    def _task_terms(self) -> dict[str, float]:
        """Extra reward terms. Stand has none."""
        return {}
