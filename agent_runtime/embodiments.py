"""Robot adapters: the public joints, state, actions, IK, cameras and cuRobo model of one robot.

An adapter has joint_names, limits {joint: (low, high)}, description, briefing, state(), action(targets),
solve_ik(position, quaternion, seed_joint_positions=...), world_to_base_pose(pose), render_camera(name),
capture_depth(name, source_control_step) and planner_model(). A multi-arm adapter
(benchmark_envs/robodojo_x5.py) also has arms (names), default_arm, an active arm that state()/action()/IK/planning
refer to, use_arm(side, interface), checking_arm(side, interface) (use_arm for a check, every command restored after
it), viewing(side) (read-only), resolve_arm(arm), commanded_targets(side, interface) and state(arm=...); observations
then carry robots {arm: state} and the robot functions take arm=.
"""
from __future__ import annotations

from .franka_geometry import load_finger_geometry


class FrankaAdapter:
    """Public joints are radians; gripper_width is total opening in metres."""

    asset_id = "panda"  # the sim_envs robot asset this adapter drives
    joint_names = tuple(f"joint{i}" for i in range(1, 8)) + ("gripper_width",)
    arm_joint_names = joint_names[:-1]
    description = "Franka Panda: seven arm joints in radians; gripper_width is total parallel-finger opening in metres (0 to 0.08)."
    # Source: sim_envs/assets/panda/panda.xml, TCP site and finger joints.
    briefing = {
        'tcp': (
            'TCP poses refer to the configured site near the fingertip pads, not the flange. '
            'Its hand-frame offset is [0,0,0.1034] m with the hand orientation; the host '
            'already includes this offset in poses and IK. Do not apply it again.'
        ),
        'coordinates': (
            'Public positions are absolute robot-base XYZ in metres. The base frame is fixed '
            'to link0. Observation tcp_pose contains position=[x,y,z] and '
            'rpy_deg=[roll,pitch,yaw], using xyz Euler angles in degrees; Python snapshot '
            'robot["tcp_pose"] uses the same dict format and convention. Arm joint angles '
            'are radians.'
        ),
        'tcp_axes': (
            'TCP-local +z points toward the fingertips; the fingers open along local +/-y. '
            'Base-frame directions depend on the current pose.'
        ),
        'gripper': (
            'gripper_width is measured total opening: 0 m closed, 0.08 m fully open. It is '
            'the sum of the finger displacements, not an exact collision-surface gap. Normal '
            'closure maintains bounded closing force with velocity feedback; explicit width '
            'commands restore position control. Gripper commands persist through arm moves '
            'and waits.'
        ),
        'finger_geometry': (
            'The TCP is near the pads, not the lowest finger collision point. Finger geometry'
            ' alone does not certify whole-arm clearance.'
        ),
        'wrist_observation': (
            'The wrist camera moves with the hand. Image center is a visual reference, not '
            'the TCP projection or an alignment target. Judge alignment using the actual '
            'fingers/contact region in both views. Image directions are not base-axis '
            'directions, and their relationship changes with hand pose.'
        ),
    }

    def planner_model(self):
        from agent_runtime.motion.curobo import CLAMP_OR_REFUSE_START
        from pathlib import Path
        import curobo
        import numpy as np
        import yaml
        from scipy.spatial.transform import Rotation

        fingers = tuple(self.engine.joint_state(j)[0] for j in self.fingers)
        if len(fingers) != 2 or not np.isfinite(fingers).all():
            raise ValueError("the measured finger positions must be two finite joint positions")
        path = Path(curobo.__file__).parent / "content/configs/robot/franka.yml"
        config = yaml.safe_load(path.read_text())
        kin = config["robot_cfg"]["kinematics"]
        kin["lock_joints"] = dict(zip(("panda_finger_joint1", "panda_finger_joint2"), fingers))
        hand = self.engine.component(self.env.context.scene.robot.entity, "links", "hand")
        hp = np.asarray(self.engine.component_pose(hand))
        tp = np.asarray(self.engine.component_pose(self.env.context.scene.robot.end_effector))
        hr = Rotation.from_quat(hp[[4, 5, 6, 3]])
        tr = Rotation.from_quat(tp[[4, 5, 6, 3]])
        translation = hr.inv().apply(tp[:3] - hp[:3])
        quat = (hr.inv() * tr).as_quat()[[3, 0, 1, 2]]
        frame = "prime_tcp"
        kin["extra_links"][frame] = {
            "fixed_transform": [*translation.tolist(), *quat.tolist()],
            "joint_name": "prime_tcp_joint", "joint_type": "FIXED",
            "link_name": frame, "parent_link_name": "panda_hand"}
        kin["tool_frames"] = [frame]
        kin["extra_links"]["attached_object"]["parent_link_name"] = frame
        kin["extra_collision_spheres"]["attached_object"] = 128
        return {"config": config, "tcp_frame": frame,
                "arm_joint_names": self.arm_joint_names,
                "start_outside_limits": dict(CLAMP_OR_REFUSE_START)}

    def __init__(self, env):
        if env.context.scene.robot.asset_id != self.asset_id:
            raise ValueError(f"{type(self).__name__} requires the {self.asset_id} asset")
        self.env = env
        self.engine = env.engine
        self.arm = env.context.scene.robot.arm_joints
        self.base = self.engine.component(env.context.scene.robot.entity, "links", "link0")
        self.fingers = tuple(self.engine.component(env.context.scene.robot.entity, "joints", name)
                             for name in ("finger_joint1", "finger_joint2"))
        model = self.engine.model
        self.limits = {name: tuple(float(x) for x in model.jnt_range[component.backend_value[1]])
                       for name, component in zip(self.arm_joint_names, self.arm)}
        self.limits["gripper_width"] = (0.0, 0.08)

    def state(self):
        import numpy as np
        from scipy.spatial.transform import Rotation

        arm = [self.engine.joint_state(joint) for joint in self.arm]
        fingers = [self.engine.joint_state(joint) for joint in self.fingers]
        tcp = self.world_to_base_pose(self.engine.component_pose(self.env.context.scene.robot.end_effector))
        rotation = Rotation.from_quat(np.asarray(tcp)[[4, 5, 6, 3]]).as_matrix()
        geometry = load_finger_geometry()
        heights = []
        for side, (opening, _) in zip(('left', 'right'), fingers):
            points = np.array(geometry['points_tcp_closed'][side], copy=True)
            points[:, 1] += opening if side == 'left' else -opening
            heights.extend((points @ rotation[2, :] + tcp[2]).tolist())
        return {
            "joint_position": {**{n: p for n, (p, _) in zip(self.arm_joint_names, arm)},
                               "gripper_width": sum(p for p, _ in fingers)},
            "joint_velocity": {**{n: v for n, (_, v) in zip(self.arm_joint_names, arm)},
                               "gripper_width": sum(v for _, v in fingers)},
            "tcp_pose": tcp,
            "tcp_pose_frame": "robot_base",
            "tcp_axes_base": {axis: rotation[:, i].tolist() for i, axis in enumerate(('x', 'y', 'z'))},
            "finger_collision_geometry": geometry['description'],
            "finger_collision_z_range_base": [min(heights), max(heights)],
        }

    def _transform_pose(self, pose, *, to_world):
        import numpy as np
        from scipy.spatial.transform import Rotation

        pose = np.asarray(pose, dtype=float)
        if pose.shape != (7,) or not np.all(np.isfinite(pose)) or abs(np.linalg.norm(pose[3:]) - 1.0) > 1e-3:
            raise ValueError("pose must be finite xyz + unit quaternion wxyz")
        base = np.asarray(self.engine.component_pose(self.base), dtype=float)
        base_rotation = Rotation.from_quat(base[[4, 5, 6, 3]])
        rotation = Rotation.from_quat(pose[[4, 5, 6, 3]])
        if to_world:
            position = base[:3] + base_rotation.apply(pose[:3])
            orientation = base_rotation * rotation
        else:
            position = base_rotation.inv().apply(pose[:3] - base[:3])
            orientation = base_rotation.inv() * rotation
        quat = orientation.as_quat()[[3, 0, 1, 2]]
        return np.r_[position, quat].tolist()

    def world_to_base_pose(self, pose):
        return self._transform_pose(pose, to_world=False)

    def base_to_world_pose(self, pose):
        return self._transform_pose(pose, to_world=True)

    def action(self, targets):
        return [targets[name] for name in self.arm_joint_names] + [targets["gripper_width"] / 2.0]

    def render_camera(self, name):
        if name != "wrist":
            raise ValueError(f"Unknown Franka camera: {name}")
        if not hasattr(self, "_wrist_camera"):
            from .cameras import WristCamera
            hand = self.engine.component(self.env.context.scene.robot.entity, "links", "hand")
            self._wrist_camera = WristCamera(self.engine, hand)
        return self._wrist_camera.render()

    def close(self):
        if hasattr(self, "_wrist_camera"):
            self._wrist_camera.close()
        if hasattr(self, '_depth_renderer'):
            self._depth_renderer.close()

    def _rgb_renderer(self, name):
        if name == 'wrist':
            self.render_camera(name)
            renderer = self._wrist_camera.renderer
        else:
            self.engine.render(name)
            renderer = self.engine._renderer
        return renderer

    def capture_depth(self, name, source_control_step):
        import numpy as np
        from scipy.spatial.transform import Rotation
        from .cameras import DepthFrame, capture_depth, make_depth_renderer
        renderer = self._rgb_renderer(name)
        if not hasattr(self, '_depth_renderer'):
            self._depth_renderer = make_depth_renderer(self.engine)
        depth, k, camera_to_world, near, far = capture_depth(renderer, self._depth_renderer, self.engine.data)
        quaternion = Rotation.from_matrix(camera_to_world[:3, :3]).as_quat()[[3, 0, 1, 2]]
        base_pose = self.world_to_base_pose(np.r_[camera_to_world[:3, 3], quaternion])
        camera_to_base = np.eye(4)
        camera_to_base[:3, :3] = Rotation.from_quat(np.asarray(base_pose)[[4, 5, 6, 3]]).as_matrix()
        camera_to_base[:3, 3] = base_pose[:3]
        return DepthFrame(depth, k, camera_to_base, source_control_step, near, far, camera=name)

    def solve_ik(self, position, quaternion, *, seed_joint_positions=None):
        # Independent MjData: solving never modifies the running physics state.
        import mujoco
        import numpy as np
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        position = np.asarray(position, dtype=float)
        quaternion = np.asarray(quaternion, dtype=float)
        if position.shape != (3,) or quaternion.shape != (4,) or not np.all(np.isfinite(position)) or not np.all(np.isfinite(quaternion)):
            raise ValueError("position must be xyz; quaternion must be wxyz, all finite")
        if abs(np.linalg.norm(quaternion) - 1.0) > 1e-3:
            raise ValueError("quaternion must be unit length")
        # Public targets are base-relative; MuJoCo FK and IK residuals are world-relative.
        world_pose = self.base_to_world_pose(np.r_[position, quaternion])
        position = np.asarray(world_pose[:3])
        quaternion = np.asarray(world_pose[3:])
        model = self.engine.model
        data = mujoco.MjData(model)
        data.qpos[:] = self.engine.data.qpos
        addresses = [int(model.jnt_qposadr[j.backend_value[1]]) for j in self.arm]
        seed = data.qpos[addresses].copy()
        lower = np.array([self.limits[n][0] for n in self.arm_joint_names])
        upper = np.array([self.limits[n][1] for n in self.arm_joint_names])
        if seed_joint_positions is not None:
            seed = np.asarray([seed_joint_positions[name] for name in self.arm_joint_names],float)
            if not np.isfinite(seed).all() or np.any(seed<lower) or np.any(seed>upper):
                raise ValueError('IK seed joint positions must be finite and within joint limits')
        object_type, object_id = self.env.context.scene.robot.end_effector.backend_value
        goal = Rotation.from_quat(quaternion[[1, 2, 3, 0]])

        def residual(q):
            data.qpos[addresses] = q
            mujoco.mj_forward(model, data)
            if object_type == mujoco.mjtObj.mjOBJ_SITE:
                point, matrix = data.site_xpos[object_id], data.site_xmat[object_id]
            elif object_type == mujoco.mjtObj.mjOBJ_BODY:
                point, matrix = data.xpos[object_id], data.xmat[object_id]
            else:
                raise ValueError("TCP must resolve to a body or site")
            rotation = Rotation.from_matrix(matrix.reshape(3, 3))
            return np.r_[10 * (point - position), (goal * rotation.inv()).as_rotvec(), 0.01 * (q - seed)]

        solved = least_squares(residual, np.clip(seed, lower + 1e-6, upper - 1e-6),
                               bounds=(lower + 1e-6, upper - 1e-6), max_nfev=300)
        error = residual(solved.x)
        if np.linalg.norm(error[:3]) / 10 > 0.003 or np.linalg.norm(error[3:6]) > 0.08:
            raise ValueError("IK target is unreachable or did not converge")
        return dict(zip(self.arm_joint_names, solved.x.tolist()))


class EmbodimentRegistry:
    def __init__(self):
        self.factories = {}

    def register(self, name, factory):
        if name in self.factories:
            raise ValueError(f"Duplicate embodiment: {name}")
        self.factories[name] = factory

    def create(self, name, env):
        if name not in self.factories:
            raise ValueError(f"Unknown embodiment: {name}")
        return self.factories[name](env)
