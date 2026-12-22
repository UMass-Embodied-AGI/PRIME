"""RoboLab's DROID robot (Franka Panda + Robotiq 2F-85) behind the runtime robot protocol.

Kinematics, limits and meshes come from RoboLab's DROID USD (robolab_description.py). The gripper action is binary:
> 0.5 drives finger_joint to pi/4 (closed), otherwise 0 (open); Isaac simulates the rest of the closed linkage.

Frames:
- Robot base: panda_link0 (+x toward the table, +z up).
- TCP: TCP_OFFSET_M along the Robotiq ``base_link`` +x (the approach axis), turned +90 degrees about its y so +z points
  toward the fingertips and the fingers open along +-y.
- gripper_width: distance between the two fingertip pads' gripping-face centres (PAD_FACES), about 0.085 m open.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .robolab_description import ARM_JOINTS, planning_urdf

# The centre of the open fingertip pads' gripping faces along the approach axis; closing carries the pads forward.
TCP_OFFSET_M = np.array([0.1301, 0.0, 0.0])
TCP_FROM_BASE_LINK = Rotation.from_euler("y", 90, degrees=True).as_matrix()
# Gripping-face centres of the fingertip pads in their inner-finger body frames
PAD_FACES = {"left_inner_finger": np.array([0.1301, 0.0425, 0.0]),
             "right_inner_finger": np.array([0.1301, -0.0425, 0.0])}
# Each inner finger rides a parallel four-bar whose driving link runs from the outer-knuckle pivot (0.0547, 0.0306) to
# the inner-finger pivot (0.0981, 0.0678) in base_link (x approach, y opening); at finger_joint angle q the pads move
# dx = L_x (cos q - 1) + L_y sin q along the approach axis.
FINGER_LINK_M = np.array([0.0981 - 0.0547, 0.0678 - 0.0306])
GRIPPER_BODIES = ("base_link", "left_outer_knuckle", "left_outer_finger", "left_inner_finger", "left_inner_knuckle",
                  "right_outer_knuckle", "right_outer_finger", "right_inner_finger", "right_inner_knuckle")
FINGER_SIDES = {"left_inner_finger": "left", "right_inner_finger": "right"}
# A gripper_width target below this fraction of the open width closes the (binary) gripper.
CLOSE_BELOW_FRACTION = 0.5
# Depth margin (m) within which an Isaac depth pixel counts as the shadow model's surface.
MASK_DEPTH_MARGIN_M = 0.02
SPHERES = Path(__file__).resolve().parents[1] / "integrations/robolab/robotiq_2f85_spheres.yml"


def _transform(position, rotation):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = rotation, position
    return t


class DroidAdapter:
    joint_names = ARM_JOINTS + ("gripper_width",)
    description = "RoboLab's DROID robot: a Franka Panda (7-DoF) with a Robotiq 2F-85 parallel gripper, in Isaac Sim."
    # replaced in the gripper briefing when close_gripper_hold_tip_lead_m is set
    close_travel_briefing = 'Closing also moves the pads about 1 cm forward along TCP +z.'
    briefing = {
        'coordinates': 'Public positions are robot-base metres; rpy_deg is extrinsic xyz Euler degrees. Arm joints '
                       'are radians.',
        'tcp_axes': 'TCP-local +z points toward the fingertips; the fingers open along local +/-y. The TCP is '
                    'between the fingertip pads; base-frame directions depend on the current pose.',
        'gripper': 'The Robotiq 2F-85 gripper is either open or closed: close_gripper closes it until the fingers '
                   'stop on what is between them (and keeps squeezing); release_gripper opens it fully. A set_gripper '
                   'width below half the open width closes it, any other width opens it. gripper_width is the '
                   'measured distance between the fingertip pads in metres (about 0.085 open). Closing also moves '
                   'the pads about 1 cm forward along TCP +z. A nonempty closure does not prove a stable grasp.',
        'control': 'The arm is a 7-DoF Franka Panda. Planned joint paths are tracked by the simulator\'s '
                   'joint-position control; tracking error is measured.',
        'wrist_observation': 'The wrist camera moves with the hand. Image center is not a TCP alignment target.'}

    def __init__(self, env):
        self.env = env
        env.robot = self
        description = env.description
        joints = {j["name"]: j for j in description["joints"]}
        self.chain = [(np.asarray(joints[n]["parent_to_child_q0"]), np.asarray(joints[n]["axis_child"]))
                      for n in ARM_JOINTS]
        self.flange = [np.asarray(joints[n]["parent_to_child_q0"]) for n in ("panda_joint8", "panda_hand_joint")]
        self.limits = {n: tuple(map(float, joints[n]["limit_rad"])) for n in ARM_JOINTS}
        poses = env.body_poses()
        self.open_width = self._pad_gap(poses)
        if not 0.07 < self.open_width < 0.1:
            raise RuntimeError(f"Robotiq 2F-85 should start open (pad gap {self.open_width:.4f} m)")
        self.limits["gripper_width"] = (0.0, float(self.open_width))
        # the planning URDF's gripper: its bodies fixed at their measured open poses relative to base_link
        base = self._pose_matrix(poses["base_link"])
        self.gripper_poses = {b: np.linalg.inv(base) @ self._pose_matrix(poses[b]) for b in GRIPPER_BODIES}
        self.urdf = planning_urdf(description, env.description_dir, self.gripper_poses)
        self._mask_renderer = None
        self.reset()

    @staticmethod
    def _pose_matrix(pose):
        from .robolab import wxyz_to_matrix
        return _transform(np.asarray(pose[0], float), wxyz_to_matrix(pose[1]))

    def _pad_gap(self, poses):
        points = [self._pose_matrix(poses[b])[:3, :3] @ PAD_FACES[b] + np.asarray(poses[b][0]) for b in PAD_FACES]
        return float(np.linalg.norm(points[0] - points[1]))

    def _joint_state(self):
        from robolab.core.utils.isaaclab_compat import as_torch
        robot = self.env.native.scene["robot"]
        names = list(robot.data.joint_names)
        order = [names.index(n) for n in ARM_JOINTS]
        q = as_torch(robot.data.joint_pos)[0].detach().cpu().numpy().astype(float)
        v = as_torch(robot.data.joint_vel)[0].detach().cpu().numpy().astype(float)
        return q[order], v[order], float(q[names.index("finger_joint")])

    def reset(self):
        self.model, self.data = self.env.shadow.model, self.env.shadow.data
        self._last_width = None
        self._closed = False

    def _base(self):
        return self.env.root_pose()

    def world_to_base_pose(self, pose):
        pose = np.asarray(pose, float)
        origin, rotation = self._base()
        r = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        return np.r_[rotation.T @ (pose[:3] - origin), Rotation.from_matrix(rotation.T @ r).as_quat()[[3, 0, 1, 2]]].tolist()

    def base_to_world_pose(self, pose):
        pose = np.asarray(pose, float)
        origin, rotation = self._base()
        r = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        return np.r_[origin + rotation @ pose[:3], Rotation.from_matrix(rotation @ r).as_quat()[[3, 0, 1, 2]]].tolist()

    def tcp_from_base_link(self, base_link):
        return base_link[:3, 3] + base_link[:3, :3] @ TCP_OFFSET_M, base_link[:3, :3] @ TCP_FROM_BASE_LINK

    def tcp_world(self):
        """The TCP from Isaac's measured base_link pose (env-local frame)."""
        return self.tcp_from_base_link(self._pose_matrix(self.env.poses["base_link"]))

    def close_tip_travel_m(self):
        """How far the fingertip pads have moved along TCP +z from their open position (FINGER_LINK_M)."""
        q = max(0.0, self._joint_state()[2])
        return max(0.0, float(FINGER_LINK_M[0] * (np.cos(q) - 1.0) + FINGER_LINK_M[1] * np.sin(q)))

    def finger_positions(self):
        half = self._pad_gap(self.env.poses) / 2
        return {"left": half, "right": half}

    def state(self):
        q, v, finger = self._joint_state()
        position, rotation = self.tcp_world()
        tcp = np.asarray(self.world_to_base_pose(np.r_[position, Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]]))
        axes = Rotation.from_quat(tcp[[4, 5, 6, 3]]).as_matrix()
        width = self._pad_gap(self.env.poses)
        velocity = 0.0 if self._last_width is None else (width - self._last_width[0]) / max(
            (self.env.loop.steps - self._last_width[1]) * self.env.control_dt, self.env.control_dt)
        if self._last_width is None or self.env.loop.steps != self._last_width[1]:
            self._last_width = (width, self.env.loop.steps)
        return {'joint_position': {**dict(zip(ARM_JOINTS, map(float, q))), 'gripper_width': width},
                'joint_velocity': {**dict(zip(ARM_JOINTS, map(float, v))), 'gripper_width': float(velocity)},
                'tcp_pose': tcp.tolist(), 'tcp_pose_frame': 'robot_base',
                'tcp_axes_base': {a: axes[:, i].tolist() for i, a in enumerate('xyz')},
                'gripper_command': 'closed' if self._closed else 'open'}

    def forward_kinematics_base(self, joints):
        """base_link (4x4) in the robot-base frame for arm joints ``joints``, from the USD joint frames."""
        transform = np.eye(4)
        for (origin, axis), q in zip(self.chain, np.asarray(joints, float)):
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(axis * q).as_matrix()
            transform = transform @ origin @ rotation
        for fixed in self.flange:
            transform = transform @ fixed
        return transform

    def forward_kinematics_world(self, joints):
        origin, rotation = self._base()
        base_link = _transform(origin, rotation) @ self.forward_kinematics_base(joints)
        position, tcp_rotation = self.tcp_from_base_link(base_link)
        return position.copy(), tcp_rotation.copy()

    def action(self, targets):
        return {'joint_targets': [targets[n] for n in ARM_JOINTS], 'gripper_width': targets['gripper_width']}

    def native_action(self, action):
        if 'targets' in action:
            force_close = action.get('gripper_mode') == 'force_close'
            action = {**action['targets']}
            if force_close:
                action['gripper_width'] = None
        width = action['gripper_width']
        self._closed = width is None or float(width) < CLOSE_BELOW_FRACTION * self.open_width
        joints = np.asarray(action['joint_targets'], float)
        if joints.shape != (7,) or not np.isfinite(joints).all():
            raise ValueError("RoboLab DROID action needs 7 finite arm joint targets")
        return np.r_[joints, 1.0 if self._closed else 0.0]

    def solve_ik(self, position, quaternion, *, seed_joint_positions=None):
        from scipy.optimize import least_squares
        seed = (np.array([seed_joint_positions[n] for n in ARM_JOINTS]) if seed_joint_positions
                else self._joint_state()[0])
        target = np.asarray(self.base_to_world_pose([*position, *quaternion]))
        goal = Rotation.from_quat(target[[4, 5, 6, 3]])

        def residual(q):
            p, r = self.forward_kinematics_world(q)
            return np.r_[10 * (p - target[:3]), (goal * Rotation.from_matrix(r).inv()).as_rotvec(), .001 * (q - seed)]
        low = np.array([self.limits[j][0] for j in ARM_JOINTS]) + 1e-6
        high = np.array([self.limits[j][1] for j in ARM_JOINTS]) - 1e-6
        solved = least_squares(residual, np.clip(seed, low, high), bounds=(low, high), max_nfev=400)
        error = residual(solved.x)
        if np.linalg.norm(error[:3]) / 10 > .002 or np.linalg.norm(error[3:6]) > .03:
            raise ValueError('Franka IK target is unreachable or did not converge')
        return dict(zip(ARM_JOINTS, solved.x.tolist()))

    def render_camera(self, name):
        return self.env.render(name)

    def camera_frame_base(self, name):
        world = self.env.camera_pose_world(name)
        origin, rotation = self._base()
        transform = np.eye(4)
        transform[:3, :3] = rotation.T @ world[:3, :3]
        transform[:3, 3] = rotation.T @ (world[:3, 3] - origin)
        return transform

    def capture_depth(self, name, source_control_step):
        from agent_runtime.cameras import DepthFrame
        depth = self.env.depth(name)
        depth = np.where(np.isfinite(depth), depth, 0.0).astype(np.float32)
        return DepthFrame(depth, self.env.intrinsics(name), self.camera_frame_base(name), source_control_step, 0.01, 10.0,
                          camera=name)

    def render_robot_mask(self, name):
        """Robot pixels: the shadow (every robot body at Isaac's pose) rendered from the Isaac camera, kept where
        Isaac's depth is not nearer than the shadow's surface."""
        import mujoco
        k, world = self.env.intrinsics(name), self.env.camera_pose_world(name)
        measured = self.env.depth(name)
        height, width = measured.shape
        camera = self.model.camera(name)
        self.model.cam_pos[camera.id] = world[:3, 3]
        self.model.cam_quat[camera.id] = Rotation.from_matrix(world[:3, :3] @ np.diag([1., -1., -1.])).as_quat()[[3, 0, 1, 2]]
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
        unknown = ~np.isfinite(measured) | (measured <= 0)
        robot &= unknown | (shadow_depth <= np.where(unknown, 0, measured) + MASK_DEPTH_MARGIN_M)
        return robot

    def eef_components(self):
        position, rotation = self.tcp_world()
        tcp = np.r_[position, Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]]
        half = self._pad_gap(self.env.poses) / 2
        components = []
        for body in GRIPPER_BODIES:
            side = FINGER_SIDES.get(body)
            axis = np.zeros(3) if side is None else (1 if side == "left" else -1) * rotation[:, 1]
            components.append((body, self.model.body(body).id, side, axis, half if side else 0.0))
        return self.model, self.data, tcp, components

    def planner_model(self):
        """The gripper is rigid at its open pose."""
        from agent_runtime.motion.curobo import CLAMP_OR_REFUSE_START, curobo_robot_configs
        import yaml
        config = yaml.safe_load((curobo_robot_configs() / 'franka.yml').read_text())
        kin = config['robot_cfg']['kinematics']
        gripper = yaml.safe_load(SPHERES.read_text())['collision_spheres']
        arm_links = [f'panda_link{i}' for i in range(8)]
        hand = ('panda_hand', 'panda_leftfinger', 'panda_rightfinger')
        kin['urdf_path'] = str(self.urdf)
        kin['asset_root_path'] = str(self.urdf.parent)
        kin['base_link'] = 'panda_link0'
        cspace = kin['cspace']
        keep = [i for i, n in enumerate(cspace['joint_names']) if n in ARM_JOINTS]
        for key in ('joint_names', 'cspace_distance_weight', 'null_space_weight', 'default_joint_position'):
            cspace[key] = [cspace[key][i] for i in keep]
        kin['lock_joints'] = {}
        kin['collision_link_names'] = arm_links + list(GRIPPER_BODIES) + ['attached_object']
        kin['mesh_link_names'] = arm_links + list(GRIPPER_BODIES)
        kin['collision_spheres'] = {**{k: v for k, v in kin['collision_spheres'].items() if k in arm_links}, **gripper}
        # the Robotiq base_link takes panda_hand's self-collision buffer and ignore pairs, every other Robotiq body
        # a finger's
        buffers = kin['self_collision_buffer']
        hand_buffer, finger_buffer = buffers.get('panda_hand', 0.0), buffers.get('panda_leftfinger', 0.0)
        buffers = {k: v for k, v in buffers.items() if k not in hand}
        for body in GRIPPER_BODIES:
            buffers[body] = hand_buffer if body == 'base_link' else finger_buffer
        kin['self_collision_buffer'] = buffers
        ignore = {}
        for link, others in kin['self_collision_ignore'].items():
            if link in hand:
                continue
            ignore[link] = [o for o in others if o not in hand] + (
                list(GRIPPER_BODIES) if any(o in hand for o in others) else [])
        for index, body in enumerate(GRIPPER_BODIES):
            ignore[body] = list(GRIPPER_BODIES[index + 1:]) + ['attached_object']
        kin['self_collision_ignore'] = ignore
        kin['grasp_contact_link_names'] = list(GRIPPER_BODIES) + ['attached_object']
        q = Rotation.from_matrix(TCP_FROM_BASE_LINK).as_quat()[[3, 0, 1, 2]]
        frame = 'robolab_tcp'
        kin['extra_links'] = {frame: {'fixed_transform': [*TCP_OFFSET_M.tolist(), *q.tolist()],
                                      'joint_name': 'robolab_tcp_joint', 'joint_type': 'FIXED', 'link_name': frame,
                                      'parent_link_name': 'base_link'},
                              'attached_object': {**kin['extra_links']['attached_object'], 'parent_link_name': frame}}
        kin['tool_frames'] = [frame]
        kin['extra_collision_spheres'] = {'attached_object': 128}
        return {'config': config, 'tcp_frame': frame, 'arm_joint_names': ARM_JOINTS,
                'start_outside_limits': dict(CLAMP_OR_REFUSE_START)}

    def close(self):
        if self._mask_renderer is not None:
            self._mask_renderer.close()
