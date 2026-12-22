"""RoboDojo episodes, run inside RoboDojo's evaluation process: deploy.py's ``eval_one_episode`` hands TASK_ENV to
``attach``. Forward kinematics, colliders and robot masks come from a MuJoCo shadow of both arms, synced from Isaac
after every action.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

ATTACHED = {}  # {"task_env": TASK_ENV}: set by attach() in RoboDojo's process before the episode is built

# USD camera axes (x right, y up, looking along -z) -> optical (x right, y down, looking along +z)
USD_TO_OPTICAL = np.diag([1., -1., -1.])


def work_dir():
    import tempfile
    return Path(os.environ.get("PRIME_RD_WORK") or Path(tempfile.gettempdir()) / f"prime_robodojo_{os.getpid()}")


def detailed_instruction(obs):
    text = (obs.get("extra_info") or {}).get("detailed_instruction")
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("the agent's instruction needs RoboDojo's obs['extra_info']['detailed_instruction'], "
                           "which this observation does not have")
    return text


def attach(task_env):
    ATTACHED["task_env"] = task_env


def _np(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "numpy") and not isinstance(value, np.ndarray):
        value = value.numpy()
    return np.asarray(value)


def with_camera_mounts(urdf, work):
    """Give the visual-only wrist-camera links (glTF meshes, dropped by MuJoCo's URDF import) their convex hulls as
    collision geometry, so robot masks include the camera mount."""
    import re
    import trimesh
    text = urdf.read_text()
    work.mkdir(parents=True, exist_ok=True)

    def collision(match):
        link, visual = match.group(1), match.group(2)
        mesh = re.search(r'filename="([^"]+\.glb)"', visual)
        if mesh is None:
            return match.group(0)
        hull = trimesh.load(urdf.parent / mesh.group(1)).to_geometry().convex_hull
        path = work / f"{link}_hull.obj"
        hull.export(path)
        geometry = visual.replace(mesh.group(1), str(path)).replace("<visual>", "<collision>").replace("</visual>", "</collision>")
        return match.group(0).replace("</link>", geometry + "\n  </link>")
    return re.sub(r'<link name="(camera_base|camera)">\s*(<visual>.*?</visual>)\s*</link>', collision, text, flags=re.S)


class X5Shadow:
    """Both X5 arms in MuJoCo, in the env-origin frame."""

    def __init__(self, urdf, mounts, work):
        import mujoco
        source = with_camera_mounts(urdf, work)
        world = mujoco.MjSpec()
        world.visual.global_.offwidth, world.visual.global_.offheight = 1280, 960
        for side, pose in mounts.items():
            arm = mujoco.MjSpec.from_string(source)
            arm.meshdir = str(Path(urdf).parent)
            frame = world.worldbody.add_frame(pos=pose[:3], quat=pose[3:7])
            frame.attach_body(arm.worldbody.first_body(), f"{side}_", "")
        # A fixed camera per RoboDojo camera; its pose and field of view are set from Isaac before a mask render.
        for name in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            world.worldbody.add_camera(name=name, pos=[0, 0, 0], quat=[1, 0, 0, 0], fovy=60)
        self.model = world.compile()
        self.data = mujoco.MjData(self.model)

    def qaddress(self, side, joint):
        return int(self.model.jnt_qposadr[self.model.joint(f"{side}_{joint}").id])

    def daddress(self, side, joint):
        return int(self.model.jnt_dofadr[self.model.joint(f"{side}_{joint}").id])


class RobodojoEnvironment:
    def __init__(self, *, task_env, image_size):
        self.native = task_env
        manager = task_env.robot_manager
        self.robots = {robot.arm_name.split("_")[0]: (index, robot)
                       for index, robot in enumerate(manager.robot_list) if robot.type == "target"}
        if set(self.robots) != {"left", "right"}:
            raise RuntimeError(f"Expected RoboDojo's dual X5 (left and right target arms), got {sorted(self.robots)}")
        # the default arm: what robot functions act on when no arm is named, and obs["robot"]
        self.arm = "right"
        self.robot_file = Path(self.robots[self.arm][1].robot_file)
        self.mounts = {side: _np(robot.entity_origin_pose).astype(float) for side, (_, robot) in self.robots.items()}
        self.shadow = X5Shadow(self.robot_file / "X5A.urdf", self.mounts, work_dir() / "shadow")
        self.engine = SimpleNamespace(model=self.shadow.model, data=self.shadow.data)
        self.control_dt = 1.0 / float(task_env.obs_manager.collect_freq)
        self.camera_names = {"agentview": "cam_head", "left_wrist": "cam_left_wrist", "right_wrist": "cam_right_wrist"}
        self.image_size = tuple(image_size)
        self.task = SimpleNamespace(definition=SimpleNamespace(id=f"robodojo/{task_env.task_name}"),
                                    instruction=lambda: self.instruction)
        self.instruction = ""
        self.robot = None
        self.reset()

    def _sync(self):
        manager = self.native.robot_manager
        for side, (index, _) in self.robots.items():
            asset = manager.robot_key[index]
            names = list(asset.data.joint_names)
            q, v = _np(asset.data.joint_pos[0]).astype(float), _np(asset.data.joint_vel[0]).astype(float)
            for name, qi, vi in zip(names, q, v):
                self.shadow.data.qpos[self.shadow.qaddress(side, name)] = qi
                self.shadow.data.qvel[self.shadow.daddress(side, name)] = vi
        import mujoco
        mujoco.mj_forward(self.shadow.model, self.shadow.data)

    def _observe(self):
        self.obs = self.native.get_obs()
        instruction = self.obs.get("instruction")
        if instruction and not self.instruction:
            # RoboDojo's short instruction (the instance-specific goal), a blank line, then its detailed instruction
            self.instruction = f"{instruction.rstrip()}\n\n{detailed_instruction(self.obs).strip()}"
        self._sync()
        return {"rgb": self.render()}

    def reset(self):
        # RoboDojo has already reset the scene to the episode's layout before eval_one_episode.
        observation = self._observe()
        self.hold = {side: list(map(float, _np(self.obs["state"][f"{side}_arm_joint_state"])))
                     for side in self.robots}
        self.hold_gripper = {side: float(_np(self.obs["action"].get(self.native.robot_manager.process_name(
            self.robots[side][1].gripper_name), [1.0])).reshape(-1)[0]) for side in self.robots}
        if self.robot is not None:
            self.robot.reset()
        return observation

    def native_action(self, commands):
        """An arm not in ``commands`` holds its joints at the reset and its initial gripper command."""
        manager = self.native.robot_manager
        action = {}
        for side, (_, robot) in self.robots.items():
            joints, fraction = commands.get(side) or (self.hold[side], self.hold_gripper[side])
            action[manager.process_name(robot.arm_name)] = [float(x) for x in joints]
            action[manager.process_name(robot.gripper_name)] = [float(fraction)]
        return action

    def step(self, action):
        from sim_envs.core.env import StepResult
        self.native.take_action(self.robot.native_action(action))
        observation = self._observe()
        ended = bool(self.native.end_flag[0])
        success = ended and bool(self.native.success[0])
        return StepResult(observation, float(success), success, ended and not success)

    def render(self, camera="agentview"):
        view = self.obs["vision"][self.camera_names[camera]]
        return np.ascontiguousarray(_np(view["color"]).astype(np.uint8)[..., :3])

    def depth(self, camera):
        return _np(self.obs["vision"][self.camera_names[camera]]["depth"]).astype(np.float32)

    def intrinsics(self, camera):
        return _np(self.obs["vision"][self.camera_names[camera]]["intrinsic_matrix"]).astype(float)

    def camera_pose_world(self, camera):
        """4x4 optical-frame (x right, y down, z forward) to env-origin-frame transform of a camera."""
        cameras = self.native.camera_manager
        index = list(cameras.camera_names[0]).index(self.camera_names[camera])
        position, quaternion = cameras.cameras_xform[0][index].get_world_pose()
        position = _np(position).reshape(-1).astype(float) - _np(self.native.robot_manager.scene.env_origins[0]).astype(float)
        quaternion = _np(quaternion).reshape(-1).astype(float)
        transform = np.eye(4)
        transform[:3, :3] = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix() @ USD_TO_OPTICAL
        transform[:3, 3] = position
        return transform

    def base_frame(self):
        """The shared robot-base frame (origin, Rotation) in the env-origin frame: midway between the two arms'
        mounts, with their common orientation."""
        poses = [self.mounts[side] for side in ("left", "right")]
        rotations = [Rotation.from_quat(pose[[4, 5, 6, 3]]) for pose in poses]
        if (rotations[0] * rotations[1].inv()).magnitude() > 1e-6:
            raise RuntimeError("RoboDojo's two X5 mounts differ in orientation; no shared base frame is defined")
        origin = (poses[0][:3] + poses[1][:3]) / 2
        left = rotations[0].inv().apply(poses[0][:3] - origin)
        if left[1] <= 0:
            raise RuntimeError(f"RoboDojo's left X5 is not on the +y side of the shared base frame: {left}")
        return origin, rotations[0]

    def close(self):
        pass  # RoboDojo owns the simulator and ends the episode itself
