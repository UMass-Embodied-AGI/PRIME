"""RoboDojo's dual ARX X5 behind the runtime robot protocol.

One arm is active at a time (``side``); ``use_arm`` switches it and the other arm holds its commanded targets.

Frames:
- Robot base: shared by both arms, origin midway between the two ``base_link`` origins, axes those of ``base_link``
  (+x toward the table, +y toward the left arm, +z up).
- TCP: 0.145 m along ``link6`` +x (RoboDojo's ``gripper_bias``), turned +90 degrees about y so +z points toward the
  fingertips and the fingers open along +-y.
- Gripper: ``joint7``/``joint8`` are prismatic, 0 (touching) to 0.044 m each; ``gripper_width`` is their sum.
  RoboDojo's 0..1 gripper fraction maps to -0.01..0.044 m per finger, so 0 keeps squeezing.
"""
from __future__ import annotations

import contextlib
import copy
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

TCP_OFFSET_LINK6 = np.array([0.145, 0.0, 0.0])
TCP_FROM_LINK6 = Rotation.from_euler("y", 90, degrees=True).as_matrix()
FINGER_TRAVEL = 0.044          # per finger, URDF joint7/joint8 upper limit
GRIPPER_SCALE = (-0.01, 0.044)  # RoboDojo robot_config.yml gripper_scale: fraction 0..1 -> per-finger target
# Arm joint limits (rad) from RoboDojo's Assets/Robots/x5/configuration/ARX_physics.usd, the planning joint limits
# (cuRobo's URDF limits, IK, command validation). The simulated URDF allows +-10 rad, which lets cuRobo plan wrapped,
# base-flipped paths.
ARM_LIMITS = {"joint1": (-np.pi, np.pi), "joint2": (0.0, np.pi), "joint3": (0.0, np.pi),
              "joint4": (-np.pi / 2, np.pi / 2), "joint5": (-np.pi / 2, np.pi / 2), "joint6": (-np.pi, np.pi)}
# The only joint limits Isaac enforces (ARX.usd, X5A.urdf): contact can push joints well past ARM_LIMITS.
SIMULATOR_LIMITS = {**{f"joint{i}": (-10.0, 10.0) for i in range(1, 6)}, "joint6": (-3.14, 3.14)}
# A start up to 0.02 rad past the planning limits is clamped; beyond it, move_tcp first moves the joints back to
# recovery_margin_rad inside their limits (see agent_runtime/motion/curobo.py START_LIMIT_POLICIES).
START_OUTSIDE_LIMITS = {"clamp_max_excess_rad": 0.02, "beyond": "recover",
                        "simulator_limits_rad": {j: list(v) for j, v in SIMULATOR_LIMITS.items()},
                        "recovery_margin_rad": 0.05}
# Locked joints in cuRobo's model are rounded to these so the planner service's per-model cache is not defeated by
# measurement noise.
LOCK_QUANTUM_RAD = 0.01
FINGER_LOCK_QUANTUM_M = 0.001
FINGER_JOINTS = ("joint7", "joint8")
# One arm's cuRobo collision model, replacing the spheres, self-collision buffers and ignores of RoboDojo's curobo.yml.
COLLISION_MODEL_FILE = Path(__file__).with_name("robodojo_x5_collision.yml")
# Depth margin (m) within which an Isaac depth pixel counts as the shadow model's surface.
MASK_DEPTH_MARGIN_M = 0.02
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))


def planning_urdf(source: Path, directory: Path, limits: dict) -> Path:
    text = source.read_text()
    text = re.sub(r'filename="(?!/)([^"]+)"', lambda m: f'filename="{source.parent / m.group(1)}"', text)
    for joint, (low, high) in limits.items():
        pattern = re.compile(rf'(<joint name="{joint}" type="revolute">.*?<limit\s+lower=")([^"]+)("\s+upper=")([^"]+)(")',
                             re.S)
        text, count = pattern.subn(lambda m: f"{m.group(1)}{low!r}{m.group(3)}{high!r}{m.group(5)}", text)
        if count != 1:
            raise RuntimeError(f"Could not find {joint}'s limit in the X5 URDF")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "X5A_planning.urdf"
    path.write_text(text)
    return path


DUAL_ROOT = "dual_base"  # the shared robot-base frame's link in the two-arm planning URDF


def dual_planning_urdf(single: Path, mounts_base: dict, directory: Path) -> Path:
    """Links and joints prefixed ``<side>_``; each arm's ``base_link`` is fixed to the ``dual_base`` root at its mount
    pose."""
    single_root = ET.parse(single).getroot()
    robot = ET.Element("robot", {"name": "x5_dual"})
    ET.SubElement(robot, "link", {"name": DUAL_ROOT})
    for side, pose in mounts_base.items():
        arm = copy.deepcopy(single_root)
        for element in arm:
            if element.tag == "link":
                element.set("name", f"{side}_{element.get('name')}")
            elif element.tag == "joint":
                element.set("name", f"{side}_{element.get('name')}")
                for tag in ("parent", "child"):
                    element.find(tag).set("link", f"{side}_{element.find(tag).get('link')}")
                mimic = element.find("mimic")
                if mimic is not None:
                    mimic.set("joint", f"{side}_{mimic.get('joint')}")
            else:
                continue
            robot.append(element)
        rpy = Rotation.from_quat(np.asarray(pose[3:7], float)[[1, 2, 3, 0]]).as_euler("xyz")
        joint = ET.SubElement(robot, "joint", {"name": f"{side}_mount", "type": "fixed"})
        ET.SubElement(joint, "origin", {"xyz": " ".join(repr(float(v)) for v in pose[:3]),
                                         "rpy": " ".join(repr(float(v)) for v in rpy)})
        ET.SubElement(joint, "parent", {"link": DUAL_ROOT})
        ET.SubElement(joint, "child", {"link": f"{side}_base_link"})
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "X5A_dual_planning.urdf"
    ET.ElementTree(robot).write(path)
    return path


def collision_model() -> dict:
    import yaml
    model = yaml.safe_load(COLLISION_MODEL_FILE.read_text())
    links = model["collision_link_names"]
    ignored = {link for key, others in model["self_collision_ignore"].items() for link in (key, *others)}
    if (set(model) != {"collision_link_names", "collision_spheres", "self_collision_buffer", "self_collision_ignore"}
            or list(model["collision_spheres"]) != links or list(model["self_collision_buffer"]) != links
            or not ignored <= set(links)):
        raise RuntimeError(f"{COLLISION_MODEL_FILE}: an inconsistent X5 collision model")
    return model


def dual_curobo_config(single: dict, sides, collision: dict) -> dict:
    """Pairs within one arm keep ``collision``'s self-collision ignores and buffers; pairs across the arms are all
    checked."""
    config = copy.deepcopy(single)
    kin = config["robot_cfg"]["kinematics"]
    links = list(collision["collision_link_names"])
    kin["base_link"] = DUAL_ROOT
    kin["collision_link_names"] = [f"{side}_{link}" for side in sides for link in links]
    kin["mesh_link_names"] = list(kin["collision_link_names"])
    kin["collision_spheres"] = {f"{side}_{link}": copy.deepcopy(collision["collision_spheres"][link])
                                for side in sides for link in links}
    kin["self_collision_buffer"] = {f"{side}_{link}": float(collision["self_collision_buffer"][link])
                                    for side in sides for link in links}
    kin["self_collision_ignore"] = {f"{side}_{link}": [f"{side}_{other}" for other in others] for side in sides
                                    for link, others in collision["self_collision_ignore"].items()}
    cspace = kin["cspace"]
    names = list(cspace["joint_names"])
    for key, value in list(cspace.items()):
        if isinstance(value, list) and len(value) == len(names) and key != "joint_names":
            cspace[key] = [v for _ in sides for v in value]
    cspace["joint_names"] = [f"{side}_{name}" for side in sides for name in names]
    return config


class X5Adapter:
    joint_names = ARM_JOINTS + ("gripper_width",)
    description = ("RoboDojo's dual ARX X5: two identical 6-DoF arms, left and right, each with a parallel gripper, "
                   "in Isaac Sim; one arm moves at a time while the other holds its commanded pose.")
    briefing = {
        'coordinates': 'Public positions are robot-base metres (one frame for both arms); rpy_deg is extrinsic xyz '
                       'Euler degrees. Arm joints are radians.',
        'tcp_axes': 'The TCP is on the gripper\'s center axis, midway between the two fingers. TCP-local +z points '
                    'toward the fingertips, which are 0.013 m beyond the TCP. The fingers open along local +/-y. '
                    'Base-frame directions depend on the current pose.',
        'gripper': 'gripper_width is the measured total finger opening in metres (0 to 0.088). '
                   'A nonempty closure does not prove a stable grasp.',
        'control': 'Each arm is a 6-DoF ARX X5: not every TCP position is reachable with every orientation. Planned '
                   'joint paths are tracked by the simulator\'s joint-position control; tracking error is measured. '
                   'If contact has pushed an arm joint past its joint limit, move_tcp first moves that joint back '
                   'inside the limit and then plans the move; its result reports this as start_recovery.',
        'wrist_observation': 'Each wrist camera moves with its hand. Image center is not a TCP alignment target.'}

    def __init__(self, env):
        self.env = env
        env.robot = self
        self.arms = tuple(sorted(env.robots))  # ("left", "right")
        self.default_arm = env.arm
        from .robodojo import work_dir
        self.urdf = planning_urdf(env.robot_file / "X5A.urdf", work_dir() / "x5", ARM_LIMITS)
        self._mask_renderer = None
        self.reset()

    def reset(self):
        import mujoco
        shadow = self.env.shadow
        self.model, self.data = shadow.model, shadow.data
        self.fk_data = mujoco.MjData(self.model)
        self.limits = {j: tuple(map(float, ARM_LIMITS[j])) for j in ARM_JOINTS}
        self.limits["gripper_width"] = (0.0, 2 * FINGER_TRAVEL)
        self.base_origin, self.base_rotation = self.env.base_frame()
        # Per arm, what it is commanded to while another arm is active: (targets, force_close), or None while it
        # has never been active (it then holds RoboDojo's own initial command, env.hold).
        self.commands = {side: None for side in self.arms}
        self._bind(self.default_arm)

    def _bind(self, side):
        if side not in self.arms:
            raise ValueError(f"arm must be one of {list(self.arms)}, got {side!r}")
        shadow = self.env.shadow
        self.side = side
        self.q = [shadow.qaddress(side, j) for j in ARM_JOINTS]
        self.v = [shadow.daddress(side, j) for j in ARM_JOINTS]
        self.fq = [shadow.qaddress(side, j) for j in FINGER_JOINTS]
        self.fv = [shadow.daddress(side, j) for j in FINGER_JOINTS]
        self.base_id = self.model.body(f"{side}_base_link").id
        self.hand_id = self.model.body(f"{side}_link6").id
        self.finger_ids = [self.model.joint(f"{side}_{j}").id for j in FINGER_JOINTS]

    def resolve_arm(self, arm=None):
        if arm is None:
            return self.default_arm
        if arm not in self.arms:
            raise ValueError(f"arm must be one of {list(self.arms)}, got {arm!r}")
        return arm

    @contextlib.contextmanager
    def viewing(self, side):
        """Read-only: state(), finger_positions(), eef_components() of ``side`` inside the block."""
        previous = self.side
        self._bind(side)
        try:
            yield self
        finally:
            self._bind(previous)

    def use_arm(self, side, interface):
        """Make ``side`` the arm the interface commands: the active arm's targets (and gripper force mode) are stored
        and held, ``side``'s are loaded (its hold command, the first time)."""
        side = self.resolve_arm(side)
        if side == self.side:
            return
        self.commands[self.side] = (dict(interface.targets), bool(interface.gripper_force_close))
        stored = self.commands[side]
        self._bind(side)
        targets, force = stored if stored is not None else (self.hold_targets(side), False)
        interface.targets, interface.gripper_force_close = dict(targets), force

    @contextlib.contextmanager
    def checking_arm(self, side, interface):
        """use_arm(side) for a check that commands nothing (check_reachable). On exit the active arm, stored commands
        and interface targets are restored exactly; switching back with use_arm would store a never-active arm's
        clipped hold command."""
        previous, commands = self.side, copy.deepcopy(self.commands)
        targets, force = dict(interface.targets), interface.gripper_force_close
        self.use_arm(side, interface)
        try:
            yield self
        finally:
            self.commands = commands
            self._bind(previous)
            interface.targets, interface.gripper_force_close = targets, force

    def hold_targets(self, side):
        hold, fraction = self.env.hold[side], self.env.hold_gripper[side]
        per_finger = GRIPPER_SCALE[0] + fraction * (GRIPPER_SCALE[1] - GRIPPER_SCALE[0])
        width = float(np.clip(2 * per_finger, *self.limits["gripper_width"]))
        return {**dict(zip(ARM_JOINTS, map(float, hold))), "gripper_width": width}

    def commanded_targets(self, side, interface):
        if side == self.side:
            return dict(interface.targets)
        stored = self.commands[side]
        if stored is None:
            return self.hold_targets(side)
        targets, force = stored
        return {**targets, "gripper_width": 0.0} if force else dict(targets)

    def measured_joints(self, side):
        shadow = self.env.shadow
        return [float(self.data.qpos[shadow.qaddress(side, j)]) for j in ARM_JOINTS]

    def planner_lock_joints(self, side):
        """Measured, not commanded: an arm held against contact sits away from its command."""
        return [round(float(np.round(v / LOCK_QUANTUM_RAD)) * LOCK_QUANTUM_RAD, 9) + 0.0
                for v in self.measured_joints(side)]

    def planner_lock_fingers(self, side):
        shadow = self.env.shadow
        out = []
        for joint in FINGER_JOINTS:
            value = float(np.clip(self.data.qpos[shadow.qaddress(side, joint)], 0.0, FINGER_TRAVEL))
            out.append(round(float(np.round(value / FINGER_LOCK_QUANTUM_M)) * FINGER_LOCK_QUANTUM_M, 9) + 0.0)
        return out

    def world_to_base_pose(self, pose):
        pose = np.asarray(pose, float)
        origin, rotation = self.base_origin, self.base_rotation
        r = Rotation.from_quat(pose[[4, 5, 6, 3]])
        return np.r_[rotation.inv().apply(pose[:3] - origin), (rotation.inv() * r).as_quat()[[3, 0, 1, 2]]].tolist()

    def base_to_world_pose(self, pose):
        pose = np.asarray(pose, float)
        origin, rotation = self.base_origin, self.base_rotation
        r = Rotation.from_quat(pose[[4, 5, 6, 3]])
        return np.r_[origin + rotation.apply(pose[:3]), (rotation * r).as_quat()[[3, 0, 1, 2]]].tolist()

    def mounts_base(self):
        """Each arm's base_link pose (xyz, wxyz) in the shared robot-base frame."""
        out = {}
        for side in self.arms:
            body = self.model.body(f"{side}_base_link").id
            quat = Rotation.from_matrix(self.data.xmat[body].reshape(3, 3)).as_quat()[[3, 0, 1, 2]]
            out[side] = self.world_to_base_pose(np.r_[self.data.xpos[body], quat])
        return out

    def tcp_world(self, data):
        hand = data.xmat[self.hand_id].reshape(3, 3)
        return data.xpos[self.hand_id] + hand @ TCP_OFFSET_LINK6, hand @ TCP_FROM_LINK6

    def finger_positions(self):
        return dict(zip(("left", "right"), (float(abs(self.data.qpos[a])) for a in self.fq)))

    def state(self, arm=None):
        if arm is not None and arm != self.side:
            with self.viewing(arm):
                return self.state()
        position, rotation = self.tcp_world(self.data)
        tcp = np.asarray(self.world_to_base_pose(np.r_[position, Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]]))
        axes = Rotation.from_quat(tcp[[4, 5, 6, 3]]).as_matrix()
        fingers = self.finger_positions()
        return {'joint_position': {**dict(zip(ARM_JOINTS, map(float, self.data.qpos[self.q]))),
                                   'gripper_width': sum(fingers.values())},
                'joint_velocity': {**dict(zip(ARM_JOINTS, map(float, self.data.qvel[self.v]))),
                                   'gripper_width': float(sum(self.data.qvel[self.fv]))},
                'tcp_pose': tcp.tolist(), 'tcp_pose_frame': 'robot_base',
                'tcp_axes_base': {a: axes[:, i].tolist() for i, a in enumerate('xyz')}}

    def forward_kinematics_world(self, joints):
        import mujoco
        self.fk_data.qpos[:] = self.data.qpos
        self.fk_data.qpos[self.q] = joints
        mujoco.mj_forward(self.model, self.fk_data)
        position, rotation = self.tcp_world(self.fk_data)
        return position.copy(), rotation.copy()

    def action(self, targets):
        return {'joint_targets': [targets[n] for n in ARM_JOINTS], 'gripper_width': targets['gripper_width']}

    def _arm_command(self, action):
        if 'targets' in action:
            force_close = action.get('gripper_mode') == 'force_close'
            action = {**action['targets']}
            if force_close:
                action['gripper_width'] = None
        width = action['gripper_width']
        if width is None:
            fraction = 0.0  # per-finger target -0.01 m: keeps squeezing whatever is between the fingers
        else:
            per_finger = float(np.clip(width, *self.limits['gripper_width'])) / 2
            fraction = (per_finger - GRIPPER_SCALE[0]) / (GRIPPER_SCALE[1] - GRIPPER_SCALE[0])
        return [float(x) for x in np.asarray(action['joint_targets'], float)], float(np.clip(fraction, 0.0, 1.0))

    def native_action(self, action):
        commands = {self.side: self._arm_command(action)}
        for side in self.arms:
            if side != self.side and self.commands[side] is not None:
                targets, force = self.commands[side]
                commands[side] = self._arm_command({'joint_targets': [targets[n] for n in ARM_JOINTS],
                                                    'gripper_width': None if force else targets['gripper_width']})
        return self.env.native_action(commands)

    def solve_ik(self, position, quaternion, *, seed_joint_positions=None):
        from scipy.optimize import least_squares
        seed = (np.array([seed_joint_positions[n] for n in ARM_JOINTS]) if seed_joint_positions
                else self.data.qpos[self.q].copy())
        target = self.base_to_world_pose([*position, *quaternion])
        goal = Rotation.from_quat(np.asarray(target)[[4, 5, 6, 3]])

        def residual(q):
            p, r = self.forward_kinematics_world(q)
            return np.r_[10 * (p - target[:3]), (goal * Rotation.from_matrix(r).inv()).as_rotvec(), .001 * (q - seed)]
        low = np.array([self.limits[j][0] for j in ARM_JOINTS]) + 1e-6
        high = np.array([self.limits[j][1] for j in ARM_JOINTS]) - 1e-6
        solved = least_squares(residual, np.clip(seed, low, high), bounds=(low, high), max_nfev=300)
        error = residual(solved.x)
        if np.linalg.norm(error[:3]) / 10 > .002 or np.linalg.norm(error[3:6]) > .03:
            raise ValueError('X5 IK target is unreachable or did not converge')
        return dict(zip(ARM_JOINTS, solved.x.tolist()))

    def render_camera(self, name):
        return self.env.render(name)

    def camera_frame_base(self, name):
        world = self.env.camera_pose_world(name)
        q = Rotation.from_matrix(world[:3, :3]).as_quat()[[3, 0, 1, 2]]
        pose = np.asarray(self.world_to_base_pose(np.r_[world[:3, 3], q]))
        transform = np.eye(4)
        transform[:3, 3] = pose[:3]
        transform[:3, :3] = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        return transform

    def capture_depth(self, name, source_control_step):
        from agent_runtime.cameras import DepthFrame
        depth = self.env.depth(name)
        depth = np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)
        return DepthFrame(depth, self.env.intrinsics(name), self.camera_frame_base(name), source_control_step, 0.01, 10.0,
                          camera=name)

    def render_robot_mask(self, name):
        """Pixels of either X5 arm: the shadow model rendered from the Isaac camera's pose and field of view, kept where
        Isaac's depth is not nearer than the shadow's surface (an object in front of the arm stays in the scene)."""
        import mujoco
        k, world = self.env.intrinsics(name), self.env.camera_pose_world(name)
        height, width = self.env.depth(name).shape
        camera = self.model.camera(self.env.camera_names[name])
        # MuJoCo cameras look along -z with +y up: the optical frame turned back.
        camera_rotation = world[:3, :3] @ np.diag([1., -1., -1.])
        self.model.cam_pos[camera.id] = world[:3, 3]
        self.model.cam_quat[camera.id] = Rotation.from_matrix(camera_rotation).as_quat()[[3, 0, 1, 2]]
        self.model.cam_fovy[camera.id] = np.degrees(2 * np.arctan(height / (2 * k[1, 1])))
        renderer = self._mask_renderer
        if renderer is None or (renderer.height, renderer.width) != (height, width):
            renderer = self._mask_renderer = mujoco.Renderer(self.model, height=height, width=width)
        mujoco.mj_forward(self.model, self.data)
        renderer.update_scene(self.data, camera=camera.id)
        renderer.enable_segmentation_rendering()
        try:
            segmentation = renderer.render().copy()
        finally:
            renderer.disable_segmentation_rendering()
        renderer.enable_depth_rendering()
        try:
            shadow_depth = renderer.render().copy()
        finally:
            renderer.disable_depth_rendering()
        robot = (segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (segmentation[..., 0] >= 0)
        measured = self.env.depth(name)
        unknown = ~np.isfinite(measured) | (measured <= 0)
        robot &= unknown | (shadow_depth <= np.where(unknown, 0, measured) + MASK_DEPTH_MARGIN_M)
        return robot

    def eef_components(self):
        position, rotation = self.tcp_world(self.data)
        tcp = np.r_[position, Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]]
        components = []
        for body in range(self.model.nbody):
            ancestor, inside = body, False
            while ancestor:
                if ancestor == self.hand_id:
                    inside = True
                    break
                ancestor = int(self.model.body_parentid[ancestor])
            if not inside:
                continue
            axis, displacement, side = np.zeros(3), 0.0, None
            for index, joint in enumerate(self.finger_ids):
                if int(self.model.jnt_bodyid[joint]) == body:
                    side = ("left", "right")[index]
                    axis = self.data.xmat[body].reshape(3, 3) @ self.model.jnt_axis[joint]
                    displacement = abs(float(self.data.qpos[self.fq[index]]))
            components.append((self.model.body(body).name, body, side, axis, displacement))
        return self.model, self.data, tcp, components

    def planner_model(self):
        """cuRobo's two-arm model planning the active arm. The other arm is locked at its measured joints, so arm-arm
        contact is caught by the self-collision check; ``arms`` lets the planner report it as arm_arm_collision."""
        import yaml
        single = yaml.safe_load((self.env.robot_file / "curobo.yml").read_text())
        directory = self.urdf.parent
        mounts = {side: [round(float(v), 9) for v in pose] for side, pose in self.mounts_base().items()}
        collision = collision_model()
        config = dual_curobo_config(single, self.arms, collision)
        kin = config['robot_cfg']['kinematics']
        kin['urdf_path'] = str(dual_planning_urdf(self.urdf, mounts, directory))
        kin['asset_root_path'] = str(self.env.robot_file)
        lock = {}
        for side in self.arms:
            lock.update({f'{side}_{j}': float(v) for j, v in zip(FINGER_JOINTS, self.planner_lock_fingers(side))})
            if side != self.side:
                lock.update({f'{side}_{j}': v for j, v in zip(ARM_JOINTS, self.planner_lock_joints(side))})
        kin['lock_joints'] = lock
        q = Rotation.from_matrix(TCP_FROM_LINK6).as_quat()[[3, 0, 1, 2]]
        frame = f'{self.side}_x5_tcp'
        kin['extra_links'] = {frame: {'fixed_transform': [*TCP_OFFSET_LINK6.tolist(), *q.tolist()],
                                      'joint_name': f'{frame}_joint', 'joint_type': 'FIXED', 'link_name': frame,
                                      'parent_link_name': f'{self.side}_link6'}}
        kin['tool_frames'] = [frame]
        links = collision['collision_link_names']
        arms = {side: {'collision_links': [f'{side}_{link}' for link in links],
                       'joints': [f'{side}_{j}' for j in ARM_JOINTS + FINGER_JOINTS]} for side in self.arms}
        return {'config': config, 'tcp_frame': frame, 'arm_joint_names': ARM_JOINTS,
                'planned_arm': self.side, 'arms': arms,
                'start_outside_limits': copy.deepcopy(START_OUTSIDE_LIMITS)}

    def close(self):
        if self._mask_renderer is not None:
            self._mask_renderer.close()
