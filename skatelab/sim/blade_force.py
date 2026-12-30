"""The blade-ice force applied to MuJoCo bodies on every physics step."""

from __future__ import annotations

import mujoco
import numpy as np
import torch

from skatelab.physics import BladeContact, BladeContactCfg, Surface


class BladeForce:
    """Applies the contact force to the named bodies. Call :meth:`apply` before each ``mj_step``."""

    def __init__(self, model, body_names, cfg: BladeContactCfg | None = None, surface: Surface | None = None):
        self.model = model
        self.ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in body_names]
        if min(self.ids) < 0:
            raise ValueError(f"unknown body in {list(body_names)}")
        self.contact = BladeContact(cfg or BladeContactCfg(), dtype=torch.float64)
        self.surface = surface
        self._vel = np.zeros(6)

    def apply(self, data) -> None:
        """Write the world-frame force and torque about each body's centre of mass into ``xfrc_applied``."""
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_comPos(self.model, data)
        mujoco.mj_comVel(self.model, data)
        for i in self.ids:
            mujoco.mj_objectVelocity(self.model, data, mujoco.mjtObj.mjOBJ_BODY, i, self._vel, 0)
            pos = torch.from_numpy(data.xpos[i].copy())
            ref = torch.from_numpy(data.xipos[i].copy())
            rot = torch.from_numpy(data.xmat[i].reshape(3, 3).copy())
            ang = torch.from_numpy(self._vel[:3].copy())
            lin = torch.from_numpy(self._vel[3:].copy())
            force, torque, _ = self.contact(pos, rot, lin, ang, ref, self.surface)
            data.xfrc_applied[i, :3] = force.numpy()
            data.xfrc_applied[i, 3:] = torque.numpy()
