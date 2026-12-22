from __future__ import annotations

from dataclasses import dataclass
import functools
from typing import Any

import numpy as np

# Contact profile shared by every environment (applied after compilation).
CONTACT_SOLREF = (0.005, 1.0)
# dmin and dmax entries of each geom's solimp vector.
CONTACT_SOLIMP_DMIN_DMAX = (0.995, 0.999)
# Rolling arm (m) of geoms with condim < 6. MuJoCo uses the larger coefficient of a contact pair, so a small value
# leaves condim 6 objects free to roll against these geoms.
CONTACT_ROLLING_FRICTION = 1e-4
# Torsional arm (m) of geoms with condim < 4, MuJoCo's default.
CONTACT_TORSIONAL_ARM = 0.005


def apply_contact_profile(model: Any) -> None:
    model.geom_solref[:, 0] = CONTACT_SOLREF[0]
    model.geom_solref[:, 1] = CONTACT_SOLREF[1]
    model.geom_solimp[:, 0] = CONTACT_SOLIMP_DMIN_DMAX[0]
    model.geom_solimp[:, 1] = CONTACT_SOLIMP_DMIN_DMAX[1]
    authored = np.asarray(model.geom_condim)
    model.geom_friction[authored < 6, 2] = CONTACT_ROLLING_FRICTION
    model.geom_friction[authored < 4, 1] = CONTACT_TORSIONAL_ARM


# Minimum MuJoCo arena (bytes): noslip builds a dense nefc x nefc matrix that can overflow the default arena.
ARENA_BYTES = 256 * 1024 * 1024

# Joint-limit profile, much stiffer than MuJoCo's default, which lets light parts be pushed far past their stops.
JOINT_LIMIT_SOLREF = (0.005, 1.0)
JOINT_LIMIT_SOLIMP = (0.95, 0.99, 0.001)


@functools.cache
def _mujoco_limit_defaults() -> tuple[np.ndarray, np.ndarray]:
    import mujoco

    probe = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><joint range="0 1"/><geom size=".1"/></body></worldbody></mujoco>')
    return probe.jnt_solref[0].copy(), probe.jnt_solimp[0].copy()


@dataclass(frozen=True)
class EntityHandle:
    value: str


@dataclass(frozen=True)
class ComponentHandle:
    """``backend_value`` is (MuJoCo object type, id)."""

    entity: EntityHandle
    namespace: str
    name: str
    backend_value: tuple[Any, int]


class MujocoEngine:
    def __init__(self, xml: str, image_size: tuple[int, int], robot_root_body: str) -> None:
        import mujoco

        self._mj = mujoco
        spec = mujoco.MjSpec.from_string(xml)
        # Robot gravity compensation, set before compilation so MuJoCo builds its gravcomp flags; robot subtree only.
        root = next(body for body in spec.bodies if body.name == robot_root_body)
        for body in [root, *root.find_all("body")]:
            body.gravcomp = 1.0
        spec.memory = max(int(spec.memory), ARENA_BYTES)
        self.model = spec.compile()
        # A 1 ms step resolves the stiff 5 ms contacts.
        self.model.opt.timestep = 0.001
        apply_contact_profile(self.model)
        self._robot_tree = int(self.model.body_rootid[self._id(mujoco.mjtObj.mjOBJ_BODY, robot_root_body)])
        self._override_joint_limits()
        self.data = mujoco.MjData(self.model)
        self.image_size = tuple(int(value) for value in image_size)
        self._renderer = None
        self._subtree_masks: dict[str, np.ndarray] = {}
        self.reset()

    def _override_joint_limits(self) -> None:
        """Stiffen limited joints that use MuJoCo's default limit parameters, except the robot's finger slides. Arm
        joints are included so contacts cannot push them past their limits, which the planner rejects as start states."""
        model = self.model
        solref0, solimp0 = _mujoco_limit_defaults()
        for joint in range(model.njnt):
            in_robot = int(model.body_rootid[int(model.jnt_bodyid[joint])]) == self._robot_tree
            hinge = int(model.jnt_type[joint]) == int(self._mj.mjtJoint.mjJNT_HINGE)
            if (model.jnt_limited[joint] and (hinge or not in_robot)
                    and np.array_equal(model.jnt_solref[joint], solref0)
                    and np.array_equal(model.jnt_solimp[joint], solimp0)):
                model.jnt_solref[joint, :2] = JOINT_LIMIT_SOLREF
                model.jnt_solimp[joint, :3] = JOINT_LIMIT_SOLIMP

    def _id(self, object_type: Any, name: str) -> int:
        value = int(self._mj.mj_name2id(self.model, object_type, name))
        if value < 0:
            raise KeyError(f"MuJoCo object not found: {name!r}")
        return value

    def entity(self, name: str) -> EntityHandle:
        self._id(self._mj.mjtObj.mjOBJ_BODY, name)
        return EntityHandle(name)

    def component(self, entity: EntityHandle, namespace: str, name: str) -> ComponentHandle:
        """A frame (site or body), joint or link (body) named ``<entity>__<name>`` or ``name``."""
        mj = self._mj.mjtObj
        object_types = {"frames": (mj.mjOBJ_SITE, mj.mjOBJ_BODY), "joints": (mj.mjOBJ_JOINT,), "links": (mj.mjOBJ_BODY,)}
        for candidate in (f"{entity.value}__{name}", name):
            for object_type in object_types[namespace]:
                value = int(self._mj.mj_name2id(self.model, object_type, candidate))
                if value >= 0:
                    return ComponentHandle(entity, namespace, candidate, (object_type, value))
        raise KeyError(f"MuJoCo {namespace} component not found: {name!r}")

    def reset(self) -> None:
        self._step_contacts = None  # no step yet: queries use current contacts
        self._mj.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        self._mj.mj_forward(self.model, self.data)

    def component_pose(self, component: ComponentHandle) -> np.ndarray:
        object_type, object_id = component.backend_value
        if object_type == self._mj.mjtObj.mjOBJ_BODY:
            return np.concatenate((self.data.xpos[object_id], self.data.xquat[object_id]))
        if object_type == self._mj.mjtObj.mjOBJ_SITE:
            quaternion = np.empty(4, dtype=np.float64)
            self._mj.mju_mat2Quat(quaternion, self.data.site_xmat[object_id])
            return np.concatenate((self.data.site_xpos[object_id], quaternion))
        raise ValueError("only body and site components have poses")

    def entity_pose(self, entity: EntityHandle) -> np.ndarray:
        body_id = self._id(self._mj.mjtObj.mjOBJ_BODY, entity.value)
        return np.concatenate((self.data.xpos[body_id], self.data.xquat[body_id]))

    def entity_velocity(self, entity: EntityHandle) -> tuple[np.ndarray, np.ndarray]:
        """(linear, angular) world velocity of the entity's body frame origin."""
        body_id = self._id(self._mj.mjtObj.mjOBJ_BODY, entity.value)
        velocity = np.empty(6, dtype=np.float64)
        # XBODY: the body frame origin that entity_pose reports, not the centre of mass.
        self._mj.mj_objectVelocity(self.model, self.data, self._mj.mjtObj.mjOBJ_XBODY, body_id, velocity, 0)
        return velocity[3:], velocity[:3]

    def joint_state(self, joint: ComponentHandle) -> tuple[float, float]:
        joint_id = self._id(self._mj.mjtObj.mjOBJ_JOINT, joint.name)
        qpos_address = int(self.model.jnt_qposadr[joint_id])
        dof_address = int(self.model.jnt_dofadr[joint_id])
        return float(self.data.qpos[qpos_address]), float(self.data.qvel[dof_address])

    _NO_CONTACTS = np.empty((0, 2), dtype=np.int32)

    def step(self, n_steps: int) -> None:
        if n_steps < 1:
            raise ValueError("n_steps must be at least 1")
        # Contact body pairs of every substep: a short impact can fall between two control-step checks.
        records = []
        for _ in range(n_steps):
            self._mj.mj_step(self.model, self.data)
            count = int(self.data.ncon)
            records.append(self.model.geom_bodyid[self.data.contact.geom[:count]] if count else self._NO_CONTACTS)
        self._step_contacts = records

    def _subtree_mask(self, entity: EntityHandle) -> np.ndarray:
        if entity.value not in self._subtree_masks:
            root = self._id(self._mj.mjtObj.mjOBJ_BODY, entity.value)
            mask = np.zeros(self.model.nbody, dtype=bool)
            mask[root] = True
            for body in range(root + 1, self.model.nbody):
                mask[body] = mask[int(self.model.body_parentid[body])]
            self._subtree_masks[entity.value] = mask
        return self._subtree_masks[entity.value]

    def touched_during_step(self, entity_a: EntityHandle, entity_b: EntityHandle) -> bool:
        """Whether two entities (subtrees) touched at any physics substep of the last step; before the first step,
        whether they touch now."""
        if self._step_contacts is None:
            records = [self.model.geom_bodyid[self.data.contact.geom[:int(self.data.ncon)]]]
        else:
            records = self._step_contacts
        mask_a, mask_b = self._subtree_mask(entity_a), self._subtree_mask(entity_b)
        return any(np.any((mask_a[bodies[:, 0]] & mask_b[bodies[:, 1]]) | (mask_a[bodies[:, 1]] & mask_b[bodies[:, 0]]))
                   for bodies in records)

    def apply_control(self, command: Any) -> None:
        value = np.asarray(command, dtype=np.float64)
        if value.shape != (self.model.nu,) or not np.all(np.isfinite(value)):
            raise ValueError(f"control command must have shape ({self.model.nu},)")
        self.data.ctrl[:] = np.clip(value, self.model.actuator_ctrlrange[:, 0], self.model.actuator_ctrlrange[:, 1])

    def render(self, camera: str) -> np.ndarray:
        """The camera's uint8 RGB image."""
        if self._renderer is None:
            height, width = self.image_size
            self._renderer = self._mj.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera)
        return np.asarray(self._renderer.render(), dtype=np.uint8).copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
