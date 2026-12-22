"""RoboLab episodes, stepped from inside RoboLab's evaluation loop: integrations/robolab/episodes.py hands its step
loop to ``attach``. Camera images are downscaled to ``image_size`` as RoboLab's video writer does (bilinear); depth is
subsampled.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ATTACHED = {}  # {"loop": episodes.StepLoop, "instruction": str}: set by attach() before the PRIME episode is built

CAMERAS = {"agentview": "over_shoulder_left_camera", "wrist": "wrist_cam"}
# OpenGL camera axes (x right, y up, looking along -z) -> optical (x right, y down, looking along +z)
OPENGL_TO_OPTICAL = np.diag([1.0, -1.0, -1.0])


def attach(loop, instruction):
    ATTACHED.update(loop=loop, instruction=instruction)


def work_dir():
    import tempfile
    return Path(os.environ.get("PRIME_RL_WORK") or Path(tempfile.gettempdir()) / f"prime_robolab_{os.getpid()}")


def _np(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def wxyz_to_matrix(q):
    q = np.asarray(q, float).reshape(-1)
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


class DroidShadow:
    """Every robot body of RoboLab's DROID USD that has a mesh, as a MuJoCo mocap body at Isaac's measured pose."""

    def __init__(self, description, description_dir, image_size):
        import mujoco
        spec = mujoco.MjSpec()
        spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
        spec.visual.global_.offheight, spec.visual.global_.offwidth = int(image_size[0]), int(image_size[1])
        self.bodies = []
        for name, entry in description["bodies"].items():
            if not entry.get("mesh"):
                continue
            spec.add_mesh(name=f"{name}_mesh", file=str(Path(description_dir) / entry["mesh"]))
            body = spec.worldbody.add_body(name=name, mocap=True, mass=0.1, inertia=[1e-4, 1e-4, 1e-4])
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_mesh", contype=1, conaffinity=1)
            self.bodies.append(name)
        for camera in CAMERAS:
            spec.worldbody.add_camera(name=camera, pos=[0, 0, 0], quat=[1, 0, 0, 0], fovy=60)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.mocap = {name: int(self.model.body_mocapid[self.model.body(name).id]) for name in self.bodies}

    def set_poses(self, poses):
        import mujoco
        for name, (position, quaternion) in poses.items():
            index = self.mocap.get(name)
            if index is not None:
                self.data.mocap_pos[index] = position
                self.data.mocap_quat[index] = quaternion
        mujoco.mj_forward(self.model, self.data)


class RobolabEnvironment:
    def __init__(self, *, loop, instruction, image_size):
        from robolab.robots.droid import DROID_USD_PATH
        from .robolab_description import extract
        self.loop, self.native = loop, loop.env
        self.image_size = tuple(int(v) for v in image_size)
        shapes = {(s.cfg.height, s.cfg.width) for s in (self.native.scene.sensors[n] for n in CAMERAS.values())}
        if len(shapes) != 1:
            raise ValueError(f"RoboLab's policy cameras differ in size: {shapes}")
        native_shape = shapes.pop()
        factor = native_shape[0] / self.image_size[0]
        if factor != int(factor) or native_shape[1] / self.image_size[1] != factor:
            raise ValueError(f"image_size {self.image_size} must divide RoboLab's camera size {native_shape}")
        self.scale = int(factor)
        self.usd_path = Path(DROID_USD_PATH)
        self.description_dir = work_dir() / "droid_description"
        self.description = extract(self.usd_path, self.description_dir)
        self.shadow = DroidShadow(self.description, self.description_dir, self.image_size)
        self.engine = SimpleNamespace(model=self.shadow.model, data=self.shadow.data)
        self.control_dt = float(self.native.step_dt)  # RoboLab's control period: decimation x physics dt
        self.camera_names = dict(CAMERAS)
        self.camera_mounts = self._camera_mounts()
        cfg = self.native.cfg
        self.task_name = getattr(cfg, "_task_name", None) or type(cfg).__name__
        self.task = SimpleNamespace(definition=SimpleNamespace(id=f"robolab/{self.task_name}"),
                                    instruction=lambda: self.instruction)
        self.instruction = instruction
        self.robot = None
        self.reset()

    def body_poses(self):
        """{body: (position env-local, quaternion w, x, y, z)} of every robot body, as Isaac simulates it."""
        from robolab.core.utils.isaaclab_compat import as_torch, quat_isaaclab_to_wxyz
        robot = self.native.scene["robot"]
        origin = _np(self.native.scene.env_origins[0]).astype(float)
        positions = _np(as_torch(robot.data.body_pos_w)[0]).astype(float) - origin
        quaternions = _np(quat_isaaclab_to_wxyz(as_torch(robot.data.body_quat_w)[0])).astype(float)
        return {name: (p, q) for name, p, q in zip(robot.data.body_names, positions, quaternions)}

    def root_pose(self):
        """The robot root (panda_link0, the robot-base frame) in the env-local frame: (position, 3x3 rotation)."""
        position, quaternion = self.body_poses()["panda_link0"]
        return position, wxyz_to_matrix(quaternion)

    def _camera_mounts(self):
        """{camera: (robot body, 4x4 OpenGL camera frame in that body)} for robot-mounted cameras. Isaac Lab reports
        such a camera's pose as of the last reset, so its current pose is computed from the body's measured pose."""
        from pxr import UsdGeom
        scene = self.native.scene
        bodies = set(scene["robot"].data.body_names)
        mounts = {}
        for camera, sensor_name in self.camera_names.items():
            path = scene.sensors[sensor_name].cfg.prim_path.format(ENV_REGEX_NS=scene.env_regex_ns)
            path = path.replace(scene.env_regex_ns, f"{scene.env_ns}/env_0")
            prim = scene.stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise ValueError(f"camera prim {path} not found")
            parent = prim.GetParent()
            if parent.GetName() not in bodies or not path.startswith(f"{scene.env_ns}/env_0/robot/"):
                continue  # a fixed camera: its reported pose is current
            local = np.array(UsdGeom.Xformable(prim).GetLocalTransformation(), dtype=float).T  # USD: row vectors
            local[:3, :3] /= np.linalg.norm(local[:3, :3], axis=0)  # pose only (a unit scale in RoboLab's spawn)
            mounts[camera] = (parent.GetName(), local)
        return mounts

    def _sync(self):
        self.poses = self.body_poses()
        self.shadow.set_poses(self.poses)

    def _observe(self):
        self.obs = self.loop.obs
        self._sync()
        return {"rgb": self.render()}

    def reset(self):
        # RoboLab has already reset the scene (episodes.prime_episode, as run_episode does).
        observation = self._observe()
        if self.robot is not None:
            self.robot.reset()
        return observation

    def step(self, action):
        from sim_envs.core.env import StepResult
        self.loop.step(self.robot.native_action(action))
        observation = self._observe()
        ended = self.loop.ended
        success = ended and bool(self.native.get_env_results()[0]["success"])
        return StepResult(observation, float(success), success, ended and not success)

    def _term(self, camera, suffix=""):
        return self.obs["image_obs"][f"{self.camera_names[camera]}{suffix}"][0]

    def render(self, camera="agentview"):
        import torch.nn.functional as F
        image = self._term(camera)[..., :3]
        if self.scale != 1:  # as RoboLab's video writer (unpack_image_obs): bilinear on the GPU
            image = F.interpolate(image.permute(2, 0, 1).unsqueeze(0).float(), scale_factor=1 / self.scale,
                                  mode="bilinear", align_corners=False).squeeze(0).permute(1, 2, 0).round().clamp(0, 255)
        return np.ascontiguousarray(_np(image).astype(np.uint8))

    def depth(self, camera):
        """Distance to the image plane (m) at the agent's resolution: every ``scale``-th pixel; no return -> nan."""
        depth = _np(self._term(camera, "_depth")).astype(np.float32).reshape(self._term(camera, "_depth").shape[:2])
        depth = depth[::self.scale, ::self.scale]
        return np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float32)

    def intrinsics(self, camera):
        k = _np(self._term(camera, "_K")).astype(float).reshape(3, 3).copy()
        k[:2] /= self.scale  # pixel j at u = j (the integer-index convention unproject_image uses)
        return k

    def camera_pose_world(self, camera):
        """4x4 optical-frame (x right, y down, z forward) to env-local transform: for a robot-mounted camera its
        body's measured pose times the mount (_camera_mounts), else RoboLab's camera_pos/_quat terms (the latter in
        the OpenGL camera convention)."""
        transform = np.eye(4)
        if camera in self.camera_mounts:
            body, mount = self.camera_mounts[camera]
            position, quaternion = self.poses[body]
            transform[:3, :3], transform[:3, 3] = wxyz_to_matrix(quaternion), position
            transform = transform @ mount
        else:
            transform[:3, :3] = wxyz_to_matrix(_np(self._term(camera, "_quat")))
            transform[:3, 3] = _np(self._term(camera, "_pos")).astype(float).reshape(3)
        transform[:3, :3] = transform[:3, :3] @ OPENGL_TO_OPTICAL
        return transform

    def close(self):
        pass  # RoboLab owns the simulator and ends the episode itself
