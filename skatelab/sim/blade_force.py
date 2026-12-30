"""The blade-ice force applied to MuJoCo bodies on every physics step.

MuJoCo knows nothing about our blade force. So, before every physics step, this file:

1. asks MuJoCo where each blade is and how fast it moves,
2. hands that to :class:`skatelab.physics.BladeContact`, which works out the force and torque from the ice,
3. writes the answer into ``data.xfrc_applied``, MuJoCo's slot for "extra outside push on this body".

Then ``mujoco.mj_step`` moves the world one step, using that push.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from skatelab.physics import BladeContact, BladeContactCfg, Surface
from skatelab.physics.fast import FastBladeContact


class BladeForce:
    """Applies the contact force to the named bodies. Call :meth:`apply` before each ``mj_step``."""

    def __init__(self, model, body_names, cfg: BladeContactCfg | None = None, surface: Surface | None = None, fast=True):
        self.model = model
        # MuJoCo refers to bodies by number. Look up the number of each blade body by its name.
        self.ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in body_names]
        if min(self.ids) < 0:  # mj_name2id returns -1 for a name it does not know
            raise ValueError(f"unknown body in {list(body_names)}")
        # float64 (double precision) so tiny sink depths, about 2 mm, are computed accurately.
        self.contact = BladeContact(cfg or BladeContactCfg(), dtype=torch.float64)
        self.surface = surface
        # On flat ice, use the fast NumPy copy of the force (about 10 times faster here). Other surfaces use PyTorch.
        self.fast = FastBladeContact(self.contact.cfg) if surface is None and fast else None
        # A reusable box for MuJoCo to write a body's speed into: 3 spin numbers, then 3 move numbers.
        self._vel = np.zeros(6)
        self._state = np.zeros((len(self.ids), 15))  # per blade: pos, ref, lin, ang (3 each) + spare

    def apply(self, data) -> None:
        """Write the world-frame force and torque about each body's centre of mass into ``xfrc_applied``."""
        # Refresh positions and speeds for the CURRENT state. Without this, MuJoCo hands back values from the
        # previous step, and the blade drifts sideways (a bug the tests caught: 3.8 m/s of drift over 10 s).
        mujoco.mj_kinematics(self.model, data)  # where every body is and how it is turned
        mujoco.mj_comPos(self.model, data)  # centres of mass
        mujoco.mj_comVel(self.model, data)  # speeds
        if self.fast is not None:
            self._apply_fast(data)
            return
        for i in self.ids:
            # Speed of body i at its centre of mass, in world directions (the last 0 means "world, not local").
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, i, self._vel, 0)
            # ``.copy()`` matters: torch.from_numpy shares memory, and MuJoCo would overwrite these next step.
            pos = torch.from_numpy(data.xpos[i].copy())  # blade centre (the body's own origin)
            ref = torch.from_numpy(data.xipos[i].copy())  # centre of mass: the torque is taken about this point
            rot = torch.from_numpy(data.xmat[i].reshape(3, 3).copy())  # how the blade is turned
            ang = torch.from_numpy(self._vel[:3].copy())  # spin speed [rad/s]
            lin = torch.from_numpy(self._vel[3:].copy())  # move speed [m/s]
            force, torque, _ = self.contact(pos, rot, lin, ang, ref, self.surface)
            # xfrc_applied row = (force x, y, z, torque x, y, z), in the world frame, about the centre of mass.
            data.xfrc_applied[i, :3] = force.numpy()
            data.xfrc_applied[i, 3:] = torque.numpy()

    def _apply_fast(self, data) -> None:
        # Same inputs as the loop above, gathered for all blades, then one NumPy call for all of them.
        ang, lin = np.zeros((len(self.ids), 3)), np.zeros((len(self.ids), 3))
        for j, i in enumerate(self.ids):
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, i, self._vel, 0)
            ang[j], lin[j] = self._vel[:3], self._vel[3:]
        ids = self.ids
        force, torque = self.fast(data.xpos[ids], data.xmat[ids].reshape(-1, 3, 3), lin, ang, data.xipos[ids])
        data.xfrc_applied[ids, :3] = force
        data.xfrc_applied[ids, 3:] = torque
