from __future__ import annotations

from typing import Any

import mujoco
import numpy as np


class PandaJointPositionController:
    """Joint and finger-width position targets, with a bounded force-close for grasping.

    An action is 8 numbers (seven arm joints in radians, the finger opening 0-0.04 m), or
    ``{"targets": <8 numbers>, "gripper_mode": "force_close"}`` with a zero finger target.
    """

    # Per-finger nominal force-close speed (a controller setting, not a hardware limit).
    gripper_closing_speed = 0.04  # m/s
    # Control steps with both fingers on one object before the closing brake is dropped.
    HOLD_STEPS = 5

    def __init__(self):
        self._model = None
        self._hold_steps = 0

    def _restore_gripper_drive(self):
        if self._model is not None:
            self._model.actuator_gainprm[self._gripper] = self._gripper_gain
            self._model.actuator_biasprm[self._gripper] = self._gripper_bias
            self._model.dof_damping[self._finger_dofs] = self._finger_damping

    def _fingers_hold_object(self, context) -> bool:
        model, data = self._model, context.engine.data
        robot_root = int(model.body_rootid[self._fingers[0]])
        touched = [set(), set()]
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            pair = (int(model.geom_bodyid[contact.geom1]), int(model.geom_bodyid[contact.geom2]))
            for side, finger in enumerate(self._fingers):
                if finger in pair:
                    other = pair[1] if pair[0] == finger else pair[0]
                    if other > 0 and int(model.body_rootid[other]) != robot_root:
                        touched[side].add(int(model.body_rootid[other]))
        return bool(touched[0] & touched[1])

    def reset(self, context) -> None:
        self._restore_gripper_drive()
        model = self._model = context.engine.model
        self._hold_steps = 0
        self._fingers = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, finger.value)
                         for finger in context.scene.robot.gripper_contacts]
        index = self._gripper = model.actuator("actuator8").id
        self._gripper_gain = model.actuator_gainprm[index].copy()
        self._gripper_bias = model.actuator_biasprm[index].copy()
        # actuator8 drives the fixed "split" tendon over both finger joints.
        tendon = int(model.actuator_trnid[index, 0])
        start, count = int(model.tendon_adr[tendon]), int(model.tendon_num[tendon])
        self._finger_coefficients = np.asarray(model.wrap_prm[start:start + count], dtype=float)
        self._finger_dofs = np.asarray([model.jnt_dofadr[joint] for joint in model.wrap_objid[start:start + count]],
                                       dtype=int)
        self._finger_damping = model.dof_damping[self._finger_dofs].copy()

    def command(self, action: Any, context) -> np.ndarray:
        force_close = isinstance(action, dict)
        if force_close:
            if set(action) != {"targets", "gripper_mode"} or action["gripper_mode"] != "force_close":
                raise ValueError("Panda action mapping requires targets and gripper_mode='force_close'")
            action = action["targets"]
        target = np.asarray(action, dtype=np.float64)
        if target.shape != (8,) or not np.all(np.isfinite(target)):
            raise ValueError("Panda action must be a finite array with shape (8,)")
        if not 0.0 <= target[7] <= 0.04:
            raise ValueError("Panda finger target must be in [0.0, 0.04] metres")
        if force_close and target[7] != 0:
            raise ValueError("force_close requires a zero finger target")

        self._restore_gripper_drive()
        if not force_close:
            self._hold_steps = 0
        else:
            model, index = self._model, self._gripper
            # Constant closing force at the asset's limit; a velocity brake limits free closing to the nominal speed.
            force = -float(model.actuator_forcerange[index, 0])
            if not np.isfinite(force) or force <= 0:
                raise ValueError("Panda closing-force limit must be finite and positive")
            model.actuator_gainprm[index] = 0
            model.actuator_biasprm[index] = 0
            model.actuator_biasprm[index, 0] = -force
            # The brake is finger-joint damping, which the implicit integrator keeps stable for the light fingers.
            # Tendon damping B = force/speed maps to joint damping B * coef_j * sum(coef). It is dropped while both
            # fingers hold one body, so a held object does not slip.
            self._hold_steps = self._hold_steps + 1 if self._fingers_hold_object(context) else 0
            if self._hold_steps < self.HOLD_STEPS:
                brake = force / self.gripper_closing_speed
                coefficients = self._finger_coefficients
                model.dof_damping[self._finger_dofs] = self._finger_damping + brake * coefficients * coefficients.sum()

        command = target.copy()
        # The Menagerie Panda maps the 0-0.04 m finger position to control values 0-255.
        command[7] *= 255.0 / 0.04
        return command
