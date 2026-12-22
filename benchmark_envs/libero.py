"""Scene building follows pear.envs.libero.LiberoEnv (mit-han-lab/pear 6b231404, Apache-2.0)."""

from __future__ import annotations

import functools
import math
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

from agent_runtime.embodiments import FrankaAdapter

SEED = 7  # the LIBERO evaluation's seed
FRAME_SIZE = 512  # LIBERO renders every camera at one resolution
STABILIZATION_STEP_N = 10  # steps after the reset while the objects settle (the LIBERO evaluation's wait)
STABILIZATION_ACTION = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])  # no motion, the gripper open

# FrankaAdapter's component names -> robosuite's (MountedPanda + PandaGripper, robosuite 1.4)
LINKS = {
    "link0": "robot0_link0",
    # the hand's collision geometry and the robot's subtree (point-cloud robot filter, end-effector export); the
    # planner's hand frame is robosuite's right_hand body, URDF panda_hand (LiberoFrankaAdapter.planner_model)
    "hand": "gripper0_right_gripper",
    "left_finger": "gripper0_leftfinger",
    "right_finger": "gripper0_rightfinger",
}
JOINTS = {**{f"joint{i}": f"robot0_joint{i}" for i in range(1, 8)},
          "finger_joint1": "gripper0_finger_joint1", "finger_joint2": "gripper0_finger_joint2"}
PLANNER_HAND = "robot0_right_hand"  # cuRobo franka.yml's panda_hand
TCP_SITE = "gripper0_grip_site"  # the OSC's end effector (controller.eef_name)
# The TCP frame is the grip site turned -90 degrees about its z axis, the fingers opening along TCP +-y and +z toward
# the fingertips (robosuite's grip site has them open along +-x). Quaternion wxyz.
TCP_FROM_SITE = (math.cos(-math.pi / 4), 0.0, 0.0, math.sin(-math.pi / 4))
CAMERAS = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
ROBOT_ENTITY = "robot0"


@dataclass(frozen=True)
class Component:
    namespace: str
    name: str
    backend_value: tuple[int, int]  # (mujoco object type, id)
    # a frame fixed to the object, turned by this quaternion (wxyz) from the object's own: component_pose reports it
    frame_offset: tuple[float, float, float, float] | None = None


@dataclass
class StepResult:
    observation: Any
    reward: float
    success: bool
    terminated: bool


class RobosuiteEngine:
    def __init__(self, scene, image_size: tuple[int, int]) -> None:
        import mujoco

        self.scene = scene
        self.model = scene.sim.model._model
        self.data = scene.sim.data._data
        self.image_size = tuple(int(v) for v in image_size)
        self._mujoco = mujoco
        self._renderer = None

    def _id(self, kind, name: str) -> int:
        index = self._mujoco.mj_name2id(self.model, kind, name)
        if index < 0:
            raise ValueError(f"no {kind} named {name!r} in the LIBERO scene")
        return int(index)

    def component(self, entity, namespace: str, name: str) -> Component:
        mujoco = self._mujoco
        if namespace == "links":
            return Component(namespace, name, (mujoco.mjtObj.mjOBJ_BODY, self._id(mujoco.mjtObj.mjOBJ_BODY,
                                                                                  LINKS.get(name, name))))
        if namespace == "joints":
            return Component(namespace, name, (mujoco.mjtObj.mjOBJ_JOINT, self._id(mujoco.mjtObj.mjOBJ_JOINT,
                                                                                   JOINTS.get(name, name))))
        if namespace == "sites":
            return Component(namespace, name, (mujoco.mjtObj.mjOBJ_SITE, self._id(mujoco.mjtObj.mjOBJ_SITE, name)))
        raise ValueError(f"unsupported component namespace {namespace!r}")

    def body(self, name: str) -> Component:
        return Component("links", name, (self._mujoco.mjtObj.mjOBJ_BODY, self._id(self._mujoco.mjtObj.mjOBJ_BODY,
                                                                                  name)))

    def component_pose(self, component: Component) -> list[float]:
        """World pose, xyz + quaternion wxyz."""
        mujoco = self._mujoco
        kind, index = component.backend_value
        if kind == mujoco.mjtObj.mjOBJ_BODY:
            return [*self.data.xpos[index].tolist(), *self.data.xquat[index].tolist()]
        if kind == mujoco.mjtObj.mjOBJ_SITE:
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, self.data.site_xmat[index])
            if component.frame_offset is not None:
                turned = np.empty(4)
                mujoco.mju_mulQuat(turned, quat, np.asarray(component.frame_offset, dtype=float))
                quat = turned
            return [*self.data.site_xpos[index].tolist(), *quat.tolist()]
        raise ValueError("component_pose needs a body or a site")

    def joint_state(self, component: Component) -> tuple[float, float]:
        index = component.backend_value[1]
        return (float(self.data.qpos[self.model.jnt_qposadr[index]]),
                float(self.data.qvel[self.model.jnt_dofadr[index]]))

    def render(self, name: str, modalities=("rgb",)) -> dict[str, np.ndarray]:
        """The renderer stays in ``_renderer`` with its scene: the depth capture reads its camera."""
        mujoco = self._mujoco
        if self._renderer is None:
            height, width = self.image_size
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._renderer._scene_option.geomgroup[0] = 0  # robosuite's collision geometry
            # robosuite's sites (gripper0_grip_site, grip_site_cylinder, ...) are visualization or semantic markers,
            # not measured surfaces: drawn, they put points at the TCP into the depth
            self._renderer._scene_option.sitegroup[:] = 0
        self._renderer.update_scene(self.data, camera=CAMERAS.get(name, name))
        return {"rgb": np.asarray(self._renderer.render(), dtype=np.uint8).copy()}

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class LazyObservation(dict):
    """The agentview frame is rendered only when read; it is absent from items()."""

    def __init__(self, engine: RobosuiteEngine) -> None:
        super().__init__()
        self._engine = engine

    def __contains__(self, key: object) -> bool:
        return key == "rgb" or super().__contains__(key)

    def __missing__(self, key: str) -> Any:
        if key != "rgb":
            raise KeyError(key)
        value = self._engine.render("agentview")["rgb"]
        dict.__setitem__(self, key, value)
        return value

    def get(self, key: str, default: Any = None) -> Any:
        return self[key] if key in self else default


class LiberoSimEnv:
    def __init__(self, suite: str, task_id: int, trial_id: int, *, image_size: tuple[int, int], horizon: int) -> None:
        """horizon: robosuite's episode horizon in its steps (the stabilization steps included)."""
        import mujoco
        import torch
        from libero.libero.benchmark import get_benchmark_dict
        from libero.libero.envs import OffScreenRenderEnv

        self.task_id = int(task_id)
        benchmark = get_benchmark_dict()[suite]()
        torch_load = torch.load  # LIBERO's init-state files predate torch.load's weights_only default
        torch.load = functools.partial(torch_load, weights_only=False)
        try:
            init_state = benchmark.get_task_init_states(self.task_id)[trial_id]
        finally:
            torch.load = torch_load
        self._render_cache: dict[tuple, Any] = {}
        self.scene = OffScreenRenderEnv(bddl_file_name=benchmark.get_task_bddl_file_path(self.task_id),
                                        camera_heights=FRAME_SIZE, camera_widths=FRAME_SIZE, hard_reset=False)
        self.scene.seed(SEED)
        self.scene.reset()
        self.scene.set_init_state(init_state)
        with self._no_render():
            for _ in range(STABILIZATION_STEP_N - 1):
                self.scene.step(STABILIZATION_ACTION)
        self.scene.step(STABILIZATION_ACTION)  # rendered, as LIBERO's evaluation renders the first observation
        self.robosuite = self.scene.env
        # robosuite reads env.horizon at every step (done = timestep >= horizon); the scene is already reset
        self.robosuite.horizon = int(horizon)
        robot = self.robosuite.robots[0]
        self.gripper = robot.gripper
        if robot.controller.name != "OSC_POSE" or robot.controller.eef_name != TCP_SITE:
            raise RuntimeError(f"LIBERO's controller changed: {robot.controller.name}, {robot.controller.eef_name}")
        self.engine = RobosuiteEngine(self.scene, image_size)
        model = self.engine.model
        self.physics_steps_per_action = round(1.0 / (self.robosuite.control_freq * model.opt.timestep))
        self.output_max = np.asarray(robot.controller.output_max, dtype=float)  # 0.05 m, 0.5 rad per input 1
        self.instruction_text = benchmark.get_task(self.task_id).language
        self.max_step_n = self.robosuite.horizon  # robosuite stops accepting steps there
        self.steps = 0

        engine = self.engine
        arm = tuple(engine.component(ROBOT_ENTITY, "joints", f"joint{i}") for i in range(1, 8))
        site = engine.component(ROBOT_ENTITY, "sites", TCP_SITE)
        tcp = Component("sites", "tcp", site.backend_value, TCP_FROM_SITE)
        self.arm_qpos = np.array([model.jnt_qposadr[j.backend_value[1]] for j in arm])
        self.tcp_site = tcp.backend_value[1]
        self.scratch = mujoco.MjData(model)  # forward kinematics of targets, never the live state
        actuators = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in self.gripper.actuators]
        ranges = model.actuator_ctrlrange[actuators]
        # robosuite: finger target = bias + weight * command, command in [-1, 1], -1 open (Robot.grip_action)
        self.grip_bias = 0.5 * (ranges[:, 1] + ranges[:, 0])
        self.grip_weight = 0.5 * (ranges[:, 1] - ranges[:, 0])
        self.grip_rate = float(self.gripper.speed) * self.physics_steps_per_action  # command change per step
        self.task = SimpleNamespace(instruction=lambda: self.instruction_text,
                                    definition=SimpleNamespace(id=f"{suite}/task_{task_id}"))
        self.context = SimpleNamespace(
            scene=SimpleNamespace(robot=SimpleNamespace(asset_id="libero_panda", entity=ROBOT_ENTITY, arm_joints=arm,
                                                        end_effector=tcp)))

    def reset(self):
        return LazyObservation(self.engine)

    def native_action(self, action) -> np.ndarray:
        """The LIBERO action (OSC_POSE delta, gripper sign) of one control step toward the embodiment's targets."""
        import mujoco
        from scipy.spatial.transform import Rotation

        force_close = isinstance(action, dict) and action.get("gripper_mode") == "force_close"
        targets = np.asarray(action["targets"] if isinstance(action, dict) else action, dtype=float)
        if targets.shape != (8,) or not np.isfinite(targets).all():
            raise ValueError("a LIBERO step takes 7 arm joint targets and one finger opening")
        model, data, scratch = self.engine.model, self.engine.data, self.scratch
        scratch.qpos[:] = data.qpos
        scratch.qpos[self.arm_qpos] = targets[:7]
        mujoco.mj_kinematics(model, scratch)
        goal_position = scratch.site_xpos[self.tcp_site].copy()
        goal_rotation = scratch.site_xmat[self.tcp_site].reshape(3, 3).copy()
        position = data.site_xpos[self.tcp_site]
        rotation = data.site_xmat[self.tcp_site].reshape(3, 3)
        # OSC_POSE: goal position = measured + delta, goal orientation = rotation(delta) @ measured, delta scaled by
        # output_max; each part scaled down whole (not clipped per axis) so the step keeps its direction
        translation = (goal_position - position) / self.output_max[:3]
        turn = Rotation.from_matrix(goal_rotation @ rotation.T).as_rotvec() / self.output_max[3:]
        translation /= max(1.0, float(np.abs(translation).max()))
        turn /= max(1.0, float(np.abs(turn).max()))
        if force_close:
            grip = 1.0
        else:
            # the finger opening target (each finger travels 0..0.04 m) as robosuite's command of finger 1
            wanted = float(np.clip((targets[7] - self.grip_bias[0]) / self.grip_weight[0], -1.0, 1.0))
            current = float(self.gripper.current_action[0])
            # command finger 1 rises when the action's sign is negative (PandaGripper.format_action)
            grip = 0.0 if abs(wanted - current) < self.grip_rate / 2 else (-1.0 if wanted > current else 1.0)
        return np.r_[translation, turn, grip]

    def step(self, action) -> StepResult:
        import mujoco

        native = self.native_action(action)
        if self.steps + STABILIZATION_STEP_N >= self.max_step_n:
            raise RuntimeError(f"robosuite's horizon ({self.max_step_n} steps) is reached: lower max_control_steps")
        with self._no_render():  # the camera observations of a step: the harness renders its own frames
            self.scene.step(native)
        self.steps += 1
        success = bool(self.robosuite._check_success())
        mujoco.mj_forward(self.engine.model, self.engine.data)
        return StepResult(LazyObservation(self.engine), 1.0 if success else 0.0, success, False)

    def support_surface(self) -> tuple[str, float]:
        """(kind, robot-base z) of the table's highest collision box top, or of the floor without a table
        (LIBERO-Object). Assumes a level base frame."""
        import mujoco

        model, data = self.engine.model, self.engine.data
        tables, floors = [], []
        for geom in range(model.ngeom):
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom])) or ""
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
            if "table" in body.lower() and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
                extent = np.abs(data.geom_xmat[geom].reshape(3, 3)[2]) @ model.geom_size[geom]
                tables.append(float(data.geom_xpos[geom][2] + extent))
            elif model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE and "floor" in name.lower():
                floors.append(float(data.geom_xpos[geom][2]))
        base = self.engine.component_pose(self.engine.component(ROBOT_ENTITY, "links", "link0"))[2]
        if tables:
            return "tabletop", max(tables) - base
        if floors:
            return "floor", max(floors) - base
        raise RuntimeError("no table or floor in the LIBERO scene")

    def render(self, camera: str = "agentview") -> np.ndarray:
        return self.engine.render(camera)["rgb"]

    def close(self) -> None:
        self.engine.close()
        if self.scene is not None:
            self.scene.close()
            self.scene = None

    @contextmanager
    def _no_render(self):
        """The scene's steps inside skip LIBERO's camera renders (their observations carry stale, zero frames)."""
        sim = self.scene.sim
        render = sim.render
        sim.render = self._zero_render
        try:
            yield
        finally:
            sim.render = render

    def _zero_render(self, width=None, height=None, *, camera_name=None, depth=False, mode="offscreen", device_id=-1,
                     segmentation=False):
        key = (height or 1, width or 1, depth)
        if key not in self._render_cache:
            frame = np.zeros((key[0], key[1], 3), dtype=np.uint8)
            self._render_cache[key] = (frame, np.zeros(key[:2], dtype=np.float32)) if depth else frame
        return self._render_cache[key]


class LiberoFrankaAdapter(FrankaAdapter):
    def __init__(self, env):
        if env.context.scene.robot.asset_id != "libero_panda":
            raise ValueError("LiberoFrankaAdapter requires a LIBERO scene (LiberoSimEnv)")
        self.env = env
        self.engine = env.engine
        self.arm = env.context.scene.robot.arm_joints
        self.base = self.engine.component(ROBOT_ENTITY, "links", "link0")
        self.fingers = tuple(self.engine.component(ROBOT_ENTITY, "joints", name)
                             for name in ("finger_joint1", "finger_joint2"))
        model = self.engine.model
        self.limits = {name: tuple(float(x) for x in model.jnt_range[component.backend_value[1]])
                       for name, component in zip(self.joint_names[:7], self.arm)}
        self.limits["gripper_width"] = (0.0, 0.08)
        self._finger_geom_cache = {}
        self.briefing = self._briefing()

    def _fingers(self):
        """(opening, opening velocity) per finger, positive when opening (finger_joint2 runs negative)."""
        return tuple((abs(p), v if p >= 0 else -v) for p, v in (self.engine.joint_state(j) for j in self.fingers))

    def _hand_to_tcp(self):
        from scipy.spatial.transform import Rotation

        hand = np.asarray(self.engine.component_pose(self.engine.body(PLANNER_HAND)))
        tcp = np.asarray(self.engine.component_pose(self.env.context.scene.robot.end_effector))
        hr = Rotation.from_quat(hand[[4, 5, 6, 3]])
        return hr.inv().apply(tcp[:3] - hand[:3]), hr.inv() * Rotation.from_quat(tcp[[4, 5, 6, 3]])

    def _briefing(self):
        offset, _ = self._hand_to_tcp()
        briefing = dict(FrankaAdapter.briefing)
        briefing["tcp"] = (
            "TCP poses refer to the gripper's grip site between the fingertip pads, not the flange. Its hand-frame "
            f"offset is {np.round(offset, 4).tolist()} m with the hand orientation; the host already includes this "
            "offset in poses and IK. Do not apply it again.")
        return briefing

    def state(self):
        from scipy.spatial.transform import Rotation

        arm = [self.engine.joint_state(joint) for joint in self.arm]
        fingers = self._fingers()
        tcp = self.world_to_base_pose(self.engine.component_pose(self.env.context.scene.robot.end_effector))
        rotation = Rotation.from_quat(np.asarray(tcp)[[4, 5, 6, 3]]).as_matrix()
        state = {
            "joint_position": {**{n: p for n, (p, _) in zip(self.joint_names[:7], arm)},
                               "gripper_width": sum(p for p, _ in fingers)},
            "joint_velocity": {**{n: v for n, (_, v) in zip(self.joint_names[:7], arm)},
                               "gripper_width": sum(v for _, v in fingers)},
            "tcp_pose": tcp,
            "tcp_pose_frame": "robot_base",
            "tcp_axes_base": {axis: rotation[:, i].tolist() for i, axis in enumerate(("x", "y", "z"))},
        }
        if not hasattr(self, "_finger_description"):
            self._finger_description = self._describe_fingers()
        state["finger_collision_geometry"] = self._finger_description
        base_z = np.concatenate([self._world_points(side) for side in ("left", "right")]) @ self._base_rotation()[:, 2]
        base_z -= np.asarray(self.engine.component_pose(self.base))[:3] @ self._base_rotation()[:, 2]
        state["finger_collision_z_range_base"] = [float(base_z.min()), float(base_z.max())]
        return state

    def _finger_geoms(self, side):
        """[(geom id, vertices in the geom frame, is a pad)] of the finger body and its subtree (robosuite's fingertip
        bodies carry the pads); non-mesh geoms by their bounding boxes."""
        import mujoco

        cache = self._finger_geom_cache
        if side not in cache:
            model = self.engine.model
            root = self.engine.component(ROBOT_ENTITY, "links", f"{side}_finger").backend_value[1]
            bodies = {root}
            for body in range(model.nbody):
                if int(model.body_parentid[body]) in bodies:
                    bodies.add(body)
            geoms = []
            for geom in np.flatnonzero(np.isin(model.geom_bodyid, list(bodies))):
                if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                    continue
                if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                    mesh = model.geom_dataid[geom]
                    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                    vertices = model.mesh_vert[start:start + count].astype(float)
                else:
                    center, half = model.geom_aabb[geom][:3], model.geom_aabb[geom][3:]
                    corners = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3)
                    vertices = center + corners * half
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom)) or ""
                geoms.append((int(geom), vertices, "pad" in name.lower()))
            if not geoms:
                raise RuntimeError(f"no collision geometry on the {side} finger")
            cache[side] = geoms
        return cache[side]

    def _world_points(self, side, pads_only=False):
        data = self.engine.data
        return np.concatenate([vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
                               for geom, vertices, pad in self._finger_geoms(side) if pad or not pads_only])

    def _base_rotation(self):
        from scipy.spatial.transform import Rotation

        pose = np.asarray(self.engine.component_pose(self.base))
        return Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()

    def _describe_fingers(self):
        from scipy.spatial.transform import Rotation

        model, data = self.engine.model, self.engine.data
        tcp = np.asarray(self.engine.component_pose(self.env.context.scene.robot.end_effector))
        to_tcp = Rotation.from_quat(tcp[[4, 5, 6, 3]]).as_matrix()
        pads, everything, axes = {}, [], {}
        for side, joint in zip(("left", "right"), self.fingers):
            index = joint.backend_value[1]
            body = int(model.jnt_bodyid[index])
            axis = data.xmat[body].reshape(3, 3) @ model.jnt_axis[index]
            displacement = float(data.qpos[model.jnt_qposadr[index]])
            # the finger closed: its points moved back along the joint axis by the joint's displacement
            closed = lambda points: (points - displacement * axis - tcp[:3]) @ to_tcp
            points, pad_points = closed(self._world_points(side)), closed(self._world_points(side, pads_only=True))
            everything.append(points)
            if len(pad_points):
                pads[side] = {"min": pad_points.min(axis=0).round(6).tolist(),
                              "max": pad_points.max(axis=0).round(6).tolist()}
            # opening direction: the joint axis signed so that opening is positive displacement
            axes[side] = np.round((axis if displacement >= 0 else -axis) @ to_tcp, 4).tolist()
        everything = np.concatenate(everything)
        return {"frame": "tcp", "units": "metres",
                "source": "the LIBERO scene's compiled robosuite PandaGripper collision geoms",
                "pad_collision_bounds_at_zero_finger_displacement": pads,
                "finger_collision_z_range_tcp": [round(float(everything[:, 2].min()), 6),
                                                 round(float(everything[:, 2].max()), 6)],
                "opening_translation": (f"The left finger opens along TCP {axes['left']} and the right along "
                                        f"{axes['right']}, each by its measured displacement. Bounds describe "
                                        "collision geometry, not guaranteed contact or free space.")}

    def planner_model(self):
        from agent_runtime.motion.curobo import CLAMP_OR_REFUSE_START, curobo_robot_configs
        import yaml

        fingers = tuple(p for p, _ in self._fingers())
        config = yaml.safe_load((curobo_robot_configs() / "franka.yml").read_text())
        kin = config["robot_cfg"]["kinematics"]
        kin["lock_joints"] = dict(zip(("panda_finger_joint1", "panda_finger_joint2"), fingers))
        translation, rotation = self._hand_to_tcp()
        frame = "prime_tcp"
        kin["extra_links"][frame] = {
            "fixed_transform": [*translation.tolist(), *rotation.as_quat()[[3, 0, 1, 2]].tolist()],
            "joint_name": "prime_tcp_joint", "joint_type": "FIXED",
            "link_name": frame, "parent_link_name": "panda_hand"}
        kin["tool_frames"] = [frame]
        kin["extra_links"]["attached_object"]["parent_link_name"] = frame
        kin["extra_collision_spheres"]["attached_object"] = 128
        return {"config": config, "tcp_frame": frame, "arm_joint_names": self.joint_names[:7],
                "start_outside_limits": dict(CLAMP_OR_REFUSE_START)}

    def solve_ik(self, position, quaternion, *, seed_joint_positions=None):
        """FrankaAdapter.solve_ik for a TCP-frame orientation: its residual reads the grip site's own frame."""
        from scipy.spatial.transform import Rotation

        q = np.asarray(quaternion, dtype=float)
        offset = np.asarray(TCP_FROM_SITE)
        site = Rotation.from_quat(q[[1, 2, 3, 0]]) * Rotation.from_quat(offset[[1, 2, 3, 0]]).inv()
        return super().solve_ik(position, site.as_quat()[[3, 0, 1, 2]].tolist(),
                                seed_joint_positions=seed_joint_positions)

    def render_camera(self, name):
        if name not in CAMERAS:
            raise ValueError(f"Unknown LIBERO camera: {name}")
        return self.engine.render(name)["rgb"]

    def _rgb_renderer(self, name):
        self.engine.render(name)
        return self.engine._renderer

