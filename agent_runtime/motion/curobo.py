"""Empty-world cuRobo TCP planning with soft temporal 6-DoF waypoints.

CUDA dependencies are loaded on the first plan. Robot geometry, TCP and joint order come from planner_model().
"""
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..protocol import InfrastructureFailure


class TcpPlanningError(ValueError):
    def __init__(self, message, reason='tcp_path_unavailable', details=None):
        super().__init__(message + ' No motion was executed.')
        self.reason = reason
        self.details = dict(details or {})


def solver_failure(what, error):
    """A cuRobo call that raised says nothing about the goal: it is an infrastructure failure, not unreachable."""
    return InfrastructureFailure(f'{what}: {type(error).__name__}: {error}')


# A measured start joint outside its limit (e.g. the wrist pushed past
# +-2.8973 rad by contact) is planned from the nearest in-limit value moved
# this far inside, so the planner and the joint-bound checks accept it.
START_LIMIT_MARGIN_RAD = 1e-3
# Excess at or below this is numerical noise, not a joint pushed past its limit.
START_LIMIT_NOISE_RAD = 1e-6
# A measured start inside the joint limits but in cuRobo's (conservative) self-collision, e.g. a wrist joint pushed
# off its command by contact, is planned from the first collision-free configuration down the self-collision cost
# (searched in steps of SELF_COLLISION_EXIT_STEP_RAD up to SELF_COLLISION_EXIT_MAX_RAD, joint-space norm, then
# SELF_COLLISION_EXIT_MARGIN_RAD further); the straight move there, which only leaves the collision, starts the plan.
SELF_COLLISION_EXIT_MAX_RAD = 0.1
SELF_COLLISION_EXIT_STEP_RAD = 0.002
SELF_COLLISION_EXIT_MARGIN_RAD = 0.005

# What a measured start outside the planning joint limits does is stated by every embodiment planned with cuRobo, in
# its planner model: planner_model()['start_outside_limits']. There is no default: a model without it, or with
# an incomplete one, is a configuration error (PlannerConfigError). Keys:
#   clamp_max_excess_rad: the largest excess (rad) that is clamped into the limits (START_LIMIT_MARGIN_RAD inside)
#     and planned from.
#   beyond: what a larger excess does.
#     'refuse': nothing is planned (start_outside_joint_limits).
#     'recover': for a simulator whose hard joint limits are wider than the planning limits. move_tcp first moves
#       every joint outside the planning limits back inside them, to recovery_margin_rad inside its limit, along a
#       straight joint-space path checked free of self-collision (on a multi-arm model also of the other arms), then
#       plans the TCP move from where that left the arm (a start already in self-collision is accepted when the motion
#       only leaves that collision). Refused (start_outside_joint_limits) when a joint is past
#       simulator_limits_rad ({joint: [lower, upper]}, the simulator's own hard limits, for every arm joint) or the
#       recovery motion is not collision-free.
START_LIMIT_POLICIES = ('refuse', 'recover')

# For robots whose simulator joint limits are the planning limits: an excess then comes only from contact wedging a
# joint against its limit, and a larger one means the limits are wrong.
CLAMP_OR_REFUSE_START = {'clamp_max_excess_rad': 0.02, 'beyond': 'refuse'}


class PlannerConfigError(RuntimeError):
    """The embodiment's planner model is incomplete (a configuration error, not a planning failure)."""


def start_limit_setting(model):
    setting = model.get('start_outside_limits') if isinstance(model, dict) else None
    where = "the embodiment's planner model (planner_model()['start_outside_limits'])"
    if not isinstance(setting, dict):
        raise PlannerConfigError(f'{where} states no start_outside_limits setting; every embodiment planned with '
                                 'cuRobo must state it (agent_runtime/motion/curobo.py START_LIMIT_POLICIES)')
    cap, beyond = setting.get('clamp_max_excess_rad'), setting.get('beyond')
    if not isinstance(cap, (int, float)) or not math.isfinite(cap) or cap < 0:
        raise PlannerConfigError(f'{where}: clamp_max_excess_rad must be a finite number >= 0, got {cap!r}')
    if beyond not in START_LIMIT_POLICIES:
        raise PlannerConfigError(f'{where}: beyond must be one of {START_LIMIT_POLICIES}, got {beyond!r}')
    if beyond == 'recover':
        margin, hard = setting.get('recovery_margin_rad'), setting.get('simulator_limits_rad')
        if not isinstance(margin, (int, float)) or not math.isfinite(margin) or margin <= 0:
            raise PlannerConfigError(f'{where}: recovery_margin_rad must be a finite number > 0, got {margin!r}')
        names = model.get('arm_joint_names') or ()
        if not isinstance(hard, dict) or any(
                not isinstance(hard.get(n), (list, tuple)) or len(hard[n]) != 2 for n in names):
            raise PlannerConfigError(f'{where}: simulator_limits_rad must give [lower, upper] for every arm joint '
                                     f'{list(names)}, got {hard!r}')
    return setting


# plan()'s cuRobo plan_pose call: PLAN_ATTEMPTS attempts (a second goal IK, with the IK sampler's next draws, and a
# second trajectory optimisation when the first attempt finds no trajectory), graph seeding never used
# (NO_GRAPH_ATTEMPT is past the last attempt), and the trajectory optimisation settings plan_pose uses without graph
# seeding (MotionPlanner._plan_pose_single). reachable() reproduces exactly this per pose (_batched_plan_pose).
PLAN_ATTEMPTS = 2
NO_GRAPH_ATTEMPT = 99
PLAN_TRAJOPT = dict(use_implicit_goal=True, finetune_attempts=1, finetune_dt_scale=0.55)
# reachable(): the largest batch one call takes (every batched goal-IK solve is padded to it), and the step budget its
# paths are validated with: move_tcp's budget is what the episode has left, not a property of the pose.
MAX_REACHABILITY_POSES = 64
REACHABILITY_STEP_BUDGET = 10**9
# The batched trajectory optimiser's problem count; more goals are solved in chunks. Its GPU memory grows with it, so
# the solver is built for each reachable() call and freed after it.
TRAJOPT_BATCH = 8


def clamp_start(start, bounds, names, margin=START_LIMIT_MARGIN_RAD):
    start = np.asarray(start, float)
    lower, upper = bounds[:, 0], bounds[:, 1]
    outside = (start < lower) | (start > upper)
    planned = start.copy()
    planned[outside] = np.clip(start[outside], lower[outside]+margin, upper[outside]-margin)
    # Floating-point noise on a joint resting at its limit (e.g. -3e-14 rad at a 0 rad bound) is clamped
    # but not reported: it is not a measured excess.
    clamped = {names[i]: {'measured_rad': float(start[i]), 'planned_start_rad': float(planned[i]),
                          'limit_rad': [float(lower[i]), float(upper[i])],
                          'side': 'lower' if start[i] < lower[i] else 'upper',
                          'excess_rad': float(max(lower[i]-start[i], start[i]-upper[i]))}
               for i in np.flatnonzero(outside)
               if max(lower[i]-start[i], start[i]-upper[i]) > START_LIMIT_NOISE_RAD}
    return planned, clamped


def start_recovery(planned_start, clamped, names, margin):
    """Policy 'recover': every joint in ``clamped`` moved to ``margin`` inside the limit it is past, the others at
    ``planned_start``."""
    target = np.asarray(planned_start, float).copy()
    joints = {}
    for index, name in enumerate(names):
        if name not in clamped:
            continue
        info = clamped[name]
        lower, upper = info['limit_rad']
        target[index] = lower+margin if info['side'] == 'lower' else upper-margin
        joints[name] = {'from_rad': info['measured_rad'], 'to_rad': float(target[index]),
                        'limit_rad': [lower, upper], 'excess_rad': info['excess_rad']}
    summary = ', '.join(f"{n} {v['from_rad']:.3f} -> {v['to_rad']:.3f} rad (limits {v['limit_rad'][0]:.3f}.."
                        f"{v['limit_rad'][1]:.3f})" for n, v in joints.items())
    return {'joints': joints, 'target': target.tolist(), 'margin_rad': float(margin), 'summary': summary}


def solo_model(model):
    """A multi-arm planner model without the other arms' collision geometry (their locked joints set to 0). Used only
    to diagnose whether the other arms made a plan fail."""
    import copy
    planned = model['planned_arm']
    others = [side for side in model['arms'] if side != planned]
    drop = {link for side in others for link in model['arms'][side]['collision_links']}
    locked = {joint for side in others for joint in model['arms'][side]['joints']}
    out = copy.deepcopy(model)
    kin = out['config']['robot_cfg']['kinematics']
    for key in ('collision_link_names', 'mesh_link_names'):
        if key in kin:
            kin[key] = [link for link in kin[key] if link not in drop]
    for key in ('collision_spheres', 'self_collision_buffer'):
        if key in kin:
            kin[key] = {link: value for link, value in kin[key].items() if link not in drop}
    if 'self_collision_ignore' in kin:
        kin['self_collision_ignore'] = {link: [o for o in value if o not in drop]
                                        for link, value in kin['self_collision_ignore'].items() if link not in drop}
    kin['lock_joints'] = {joint: (0.0 if joint in locked else value) for joint, value in kin['lock_joints'].items()}
    del out['arms']  # a single-arm model: its failures are not diagnosed again
    return out


def densify(path, step=.005):
    """The joint path sampled so that no joint moves more than ``step`` rad between samples (its rows kept)."""
    path = np.asarray(path, float)
    dense = []
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, math.ceil(float(np.max(np.abs(b-a)))/step))
        dense.extend(a+(b-a)*f for f in np.linspace(0, 1, n, endpoint=False))
    dense.append(path[-1])
    return np.array(dense)


def _diagnosable(error):
    error.arm_diagnosable = True
    return error


def _strip(link, side):
    return link[len(side)+1:] if link.startswith(f'{side}_') else link


def _contact(arm, link, other_arm, other_link, depth):
    return {'arm': arm, 'link': _strip(link, arm), 'other_arm': other_arm, 'other_link': _strip(other_link, other_arm),
            'penetration_m': round(float(depth), 4)}


def _contact_text(contact, capital=False):
    where = {'goal': ' at the goal', 'path': ' along the path'}.get(contact.get('at'), '')
    return (f"{'The' if capital else 'the'} {contact['arm']} arm's {contact['link']} would collide with the {contact['other_arm']} arm's "
            f"{contact['other_link']}{where}")


def _public_recovery(recovery):
    return {key: recovery[key] for key in ('joints', 'margin_rad', 'summary', 'start_in_self_collision',
                                           'self_collision_exit')
            if key in recovery}


# Multi-arm diagnosis: solo planners (solo_model) by their setup, shared by every planner of this process (the
# planner service keeps several planners of one arm, one per configuration of the other arm; their solo model is the
# same). Built on the first failure that is diagnosed; at most this many are kept.
SOLO_PLANNERS = {}
SOLO_PLANNER_CACHE = 4


@dataclass
class TcpPlan:
    joints: np.ndarray  # Includes measured initial joints; public embodiment order.
    complete: bool
    details: dict


@dataclass
class Trajectory:
    """What cuRobo's plan_pose gave for one goal, once its goal IK solved (plan_pose returns None when it never
    does): found, whether its trajectory optimisation succeeded; path, the found trajectory's interpolated joints
    (planner joint order), else None."""
    found: bool
    path: np.ndarray = None


def reference_poses(start_pose, position, quaternion, progress):
    progress = np.asarray(progress, float)
    u = progress*progress*(3-2*progress)
    start_pose = np.asarray(start_pose, float)
    positions = start_pose[:3] + u[:, None]*(np.asarray(position)-start_pose[:3])
    rotations = Rotation.from_quat(np.array([start_pose[3:], quaternion])[:, [1, 2, 3, 0]])
    quaternions = Slerp([0, 1], rotations)(u).as_quat()[:, [3, 0, 1, 2]]
    return positions, quaternions


def _speed_ratio(path, xyz, quat, dt, limits, joint_limits):
    rotation = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
    return max(
        float(np.max(np.abs(np.diff(path, axis=0))/dt/joint_limits[None])),
        float(np.max(np.linalg.norm(np.diff(xyz, axis=0), axis=1)))/dt/limits['translation_m_s'],
        float(np.max((rotation[1:]*rotation[:-1].inv()).magnitude()))/dt/limits['rotation_rad_s'])


def retime_path(path, fk, dt, limits, model_joint_limits, step_budget, economy=None):
    """Slow a joint-space curve; sample only the affordable prefix if incomplete. economy (config.control_economy):
    retime to path_speed_fraction of the limits with at least path_min_steps steps, which may also speed it up."""
    if not math.isfinite(dt) or dt <= 0 or any(not math.isfinite(v) or v <= 0 for v in limits.values()):
        raise TcpPlanningError('TCP motion speed limits and control_dt must be positive')
    if step_budget < 1:
        raise TcpPlanningError('No control steps remain', 'control_step_budget')
    joint_limits = np.minimum(model_joint_limits, limits['joint_rad_s'])
    xyz, quat = fk(path)
    ratio0 = _speed_ratio(path, xyz, quat, dt, limits, joint_limits)
    if economy is None:
        factor = max(1., ratio0)
    else:
        factor = max(ratio0/economy['path_speed_fraction'], economy['path_min_steps']/max(1, len(path)-1))
    for _ in range(8):
        steps = max(1, math.ceil((len(path)-1)*factor))
        progress = np.arange(min(steps, step_budget)+1)/steps
        indices = progress*(len(path)-1)
        output = np.stack([np.interp(indices, np.arange(len(path)), path[:, j])
                           for j in range(path.shape[1])], axis=1)
        xyz, quat = fk(output)
        ratio = _speed_ratio(output, xyz, quat, dt, limits, joint_limits)
        if ratio <= 1+1e-6:
            return output, steps <= step_budget, progress, steps
        factor *= ratio*1.001
    raise TcpPlanningError('Retiming could not satisfy TCP and joint speed limits')


def _memoise_kernel_hashes():
    """Memoise CudaCoreKernelCache.get_kernel_hash, which hashes the kernel source files from disk on every launch.
    The sources do not change while a process runs."""
    from curobo._src.curobolib.backends.cuda_core_backend.kernel_cache import CudaCoreKernelCache
    original = CudaCoreKernelCache.get_kernel_hash
    if getattr(original, 'memoised', False):
        return
    hashes = {}

    def get_kernel_hash(self, source_files, kernel_name, compile_flags):
        key = (tuple(str(f) for f in source_files), kernel_name, tuple(compile_flags), self.arch)
        if key not in hashes:
            hashes[key] = original(self, source_files, kernel_name, compile_flags)
        return hashes[key]
    get_kernel_hash.memoised = True
    CudaCoreKernelCache.get_kernel_hash = get_kernel_hash


def _lm_per_goal_exit(lm, solve):
    """Run ``solve`` (a batched solve of cuRobo's LM seed IK solver ``lm``) so that each goal stops where it would
    stop alone. The LM stops only once every goal of the batch has a converged seed, so here each goal's rows of the
    SeedIKState are frozen from the round its own exit condition holds. Goals are independent in every LM step.
    The wrappers are instance attributes of ``lm`` for this call only."""
    import dataclasses
    step, exit_condition = lm._levenberg_marquardt_step_inner_iterations, lm._calculate_exit_condition
    frozen = {'done': None, 'saved': None, 'state': None}

    def restore(state):
        done, saved = frozen['done'], frozen['saved']
        if done is not None and bool(done.any()):
            rows = done.repeat_interleave(lm._num_seeds)  # (problems x seeds) rows of the frozen goals
            for field in dataclasses.fields(state):
                value = getattr(state, field.name)
                if value is not None and saved[field.name] is not None:
                    value[rows] = saved[field.name][rows]
        return state

    def stepped(state, goal_tool_poses):
        frozen['state'] = restore(step(state, goal_tool_poses))
        return frozen['state']

    def exit_check(success, success_num_seeds, batch_success_threshold, batch_size):
        # each goal's own exit condition, as when solved alone
        done = success.reshape(len(success), -1).sum(dim=-1) >= success_num_seeds
        newly = done if frozen['done'] is None else done & ~frozen['done']
        if bool(newly.any()):
            rows = newly.repeat_interleave(lm._num_seeds)
            state = frozen['state']
            if frozen['saved'] is None:
                frozen['saved'] = {f.name: (None if getattr(state, f.name) is None else getattr(state, f.name).clone())
                                   for f in dataclasses.fields(state)}
            else:
                for name, saved in frozen['saved'].items():
                    if saved is not None:
                        saved[rows] = getattr(state, name)[rows]
            frozen['done'] = done if frozen['done'] is None else frozen['done'] | done
        return exit_condition(success, success_num_seeds, batch_success_threshold, batch_size)

    names = ('_levenberg_marquardt_step_inner_iterations', '_calculate_exit_condition')
    own = {name: vars(lm)[name] for name in names if name in vars(lm)}  # instance attributes to put back
    lm._levenberg_marquardt_step_inner_iterations, lm._calculate_exit_condition = stepped, exit_check
    try:
        return solve()
    finally:
        for name in names:
            if name in own:
                setattr(lm, name, own[name])
            else:
                delattr(lm, name)


def _cache_value(value):
    # Ignore floating-point roundoff in the measured hand-to-TCP rigid transform.
    if isinstance(value, (float, np.floating)):
        return round(float(value), 12)
    if isinstance(value, dict):
        return {k: _cache_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_cache_value(v) for v in value]
    return value


class CuroboTcpPlanner:
    def __init__(self, session):
        self.session = session
        self.planner = self.checker = self.batch_ik = self.batch_trajopt = None
        self._key = self._arm_pairs = None
        self.costs = []

    def close(self):
        if self.batch_ik is not None:
            self.batch_ik.destroy()
        if self.batch_trajopt is not None:
            self.batch_trajopt[0].destroy()
        if self.planner is not None:
            self.planner.destroy()
        self.planner = self.checker = self.batch_ik = self.batch_trajopt = None
        self._key = self._arm_pairs = None
        self.costs = []

    def _setup(self):
        import torch
        import warp as wp
        from curobo.types import DeviceCfg
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo._src.types.robot import RobotCfg
        from curobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg
        from .temporal_pose_cost import install_temporal_costs

        if not torch.cuda.is_available():
            raise InfrastructureFailure('cuRobo TCP planning requires CUDA')
        model = self.session.robot.planner_model()
        start_limit_setting(model)
        key = json.dumps(_cache_value(model), sort_keys=True)
        if self.planner is not None and key == self._key:
            return
        self.close()
        _memoise_kernel_hashes()
        wp.init()
        device = DeviceCfg(device=torch.device('cuda:0'), dtype=torch.float32)
        robot_cfg = RobotCfg.create(model['config'], device)
        self.model, self.device = model, device
        self._planner_cfg = dict(
            robot=robot_cfg, scene_model=None, self_collision_check=True, device_cfg=device,
            num_ik_seeds=16, num_trajopt_seeds=4, use_cuda_graph=False,
            random_seed=self.session.config.seed, interpolation_dt=self.session.control_dt,
            position_tolerance=self.session.interface.position_tolerance,
            orientation_tolerance=self.session.interface.rotation_tolerance,
            interpolation_buffer_size=1000)
        self.planner = MotionPlanner(MotionPlannerCfg.create(**self._planner_cfg))
        try:
            self.costs = install_temporal_costs(self.planner.trajopt_solver)
            self.checker = RobotCollisionChecker(RobotCollisionCheckerCfg.load_from_config(
                robot_config=robot_cfg, scene_model=None, device_cfg=device, self_collision_activation_distance=0.))
            self.checker.kinematics = self.planner.kinematics
        except Exception:
            self.close()
            raise
        self._key = key

    def _state(self, positions):
        import torch
        from curobo.types import JointState
        return JointState.from_position(torch.as_tensor(
            np.ascontiguousarray(positions), device=self.device.device, dtype=self.device.dtype),
            joint_names=self.planner.joint_names)

    def _goal(self, positions, quaternions, batch=1):
        """TCP poses as a cuRobo goal of ``batch`` problems: batch=1, one problem whose rows are a pose sequence (a
        goal, or a temporal reference); batch=len(positions), one single-pose problem per row (batched IK)."""
        import torch
        from curobo.types import GoalToolPose
        device, dtype = self.device.device, self.device.dtype
        return GoalToolPose(tool_frames=[self.model['tcp_frame']],
            position=torch.as_tensor(positions, device=device, dtype=dtype).reshape(batch, -1, 1, 1, 3).contiguous(),
            quaternion=torch.as_tensor(quaternions, device=device, dtype=dtype).reshape(batch, -1, 1, 1, 4).contiguous())

    def _fk(self, path):
        pose = self.planner.compute_kinematics(self._state(path)).tool_poses.get_link_pose(self.model['tcp_frame'])
        return (pose.position.detach().cpu().numpy().reshape(-1, 3),
                pose.quaternion.detach().cpu().numpy().reshape(-1, 4))

    def _ready(self):
        try:
            self._setup()
        except (TcpPlanningError, PlannerConfigError):
            raise
        except (ImportError, AttributeError, RuntimeError, ValueError) as error:
            raise solver_failure('cuRobo setup failed', error) from error

    def _start(self, state):
        """(planning start, clamped joints, joint bounds, measured TCP pose, start recovery or None) of a plan or IK
        check from ``state``, after checking the planner's FK of the measured start against the measured TCP pose.
        The measured start is clamped into the joint limits up to the model's start_outside_limits
        clamp_max_excess_rad; beyond it, policy 'refuse' raises start_outside_joint_limits and policy 'recover'
        returns the start_recovery() whose target is the planning start (refused past simulator_limits_rad)."""
        names = self.model['arm_joint_names']
        if tuple(names) != tuple(n for n in self.session.robot.joint_names if n != 'gripper_width'):
            raise InfrastructureFailure('Planner and public arm joint ordering do not match')
        setting = start_limit_setting(self.model)
        start = np.array([state['joint_position'][name] for name in names])
        bounds = np.array([self.session.robot.limits[name] for name in names])
        planned_start, clamped = clamp_start(start, bounds, names)
        cap = float(setting['clamp_max_excess_rad'])
        too_far = sorted(n for n, v in clamped.items() if v['excess_rad'] > cap)
        recovery = None
        if too_far and setting['beyond'] == 'refuse':
            raise self._failure(
                f'The measured start is more than {cap} rad past a joint limit, '
                'larger than contact can push a joint in this simulation; it was not clamped or planned.',
                clamped, extra={'start_limit_max_excess_rad': cap, 'start_joints_beyond_max_excess': too_far})
        if too_far:
            hard = {n: [float(v) for v in setting['simulator_limits_rad'][n]] for n in names}
            beyond = sorted(n for n, v in clamped.items() if not hard[n][0] <= v['measured_rad'] <= hard[n][1])
            if beyond:
                raise self._failure(
                    "The measured start is past the simulator's hard joint limits "
                    f"({', '.join(f'{n} {hard[n][0]:.3f}..{hard[n][1]:.3f}' for n in beyond)}); "
                    'it was not recovered or planned.', clamped,
                    extra={'start_limit_max_excess_rad': cap, 'start_joints_beyond_max_excess': too_far,
                           'start_joints_beyond_simulator_limits': beyond,
                           'simulator_limits_rad': {n: hard[n] for n in beyond}})
            recovery = start_recovery(planned_start, clamped, names, float(setting['recovery_margin_rad']))
            recovery['start'] = start.tolist()
            planned_start = np.asarray(recovery['target'], float)
        elif self._self_collision(planned_start[None])[0]:
            recovery = self._self_collision_exit(start, planned_start, bounds, names)
            if recovery is not None:
                planned_start = np.asarray(recovery['target'], float)
        measured = np.asarray(state['tcp_pose'], float)
        actual_p, actual_q = self._fk(start[None])
        mismatch_p = float(np.linalg.norm(actual_p[0]-measured[:3]))
        mismatch_r = float((Rotation.from_quat(actual_q[0, [1, 2, 3, 0]])
                            * Rotation.from_quat(measured[[4, 5, 6, 3]]).inv()).magnitude())
        interface = self.session.interface
        if mismatch_p > min(.001, interface.position_tolerance/2) or mismatch_r > min(.001, interface.rotation_tolerance/2):
            raise TcpPlanningError(f'Planner/embodiment TCP mismatch: {mismatch_p} m, {mismatch_r} rad')
        if recovery is not None:
            self._check_recovery(recovery)
        return planned_start, clamped, bounds, measured, recovery

    def reachable(self, positions, quaternions, *, state, limits):
        """For each TCP pose (Nx3 robot-base metres, Nx4 wxyz): {'reachable': whether plan() would plan a move to it
        from ``state``}; nothing moves. Runs plan()'s own decision steps with only the cuRobo solve batched
        (_batched_plan_pose). A start that needs recovery is evaluated from the recovered start; the control steps
        left, the recovery's duration and contacts are not covered."""
        positions = np.asarray(positions, float).reshape(-1, 3)
        quaternions = np.asarray(quaternions, float).reshape(-1, 4)
        if len(positions) != len(quaternions) or not 1 <= len(positions) <= MAX_REACHABILITY_POSES:
            raise ValueError(f'reachability takes 1 to {MAX_REACHABILITY_POSES} poses with one quaternion each')
        self._ready()
        planned_start, _, bounds, measured, recovery = self._start(state)
        if recovery is not None:
            p, q = self._fk(planned_start[None])
            measured = np.r_[p[0], q[0]]
        reachable = [False]*len(positions)
        try:
            outcomes = self._batched_plan_pose(positions, quaternions, planned_start, measured)(
                list(range(len(positions))))
        finally:
            self._release_batch_trajopt()
        for i, outcome in outcomes.items():
            if outcome is not None and outcome.found:
                try:
                    self._validated_path(outcome.path, positions[i], quaternions[i], planned_start, bounds, limits,
                                         REACHABILITY_STEP_BUDGET)
                    reachable[i] = True
                except TcpPlanningError:
                    pass
        return [{'reachable': value} for value in reachable]

    def _trajectory(self, result, row=0):
        """Goal ``row`` of a trajectory optimisation result: None for no result (no goal IK), else a Trajectory."""
        if result is None:
            return None
        rows = result.success.shape[0]
        if not bool(result.success[row].any().item()):
            return Trajectory(False)
        js = result.interpolated_trajectory
        count = int(result.interpolated_last_tstep.detach().cpu().reshape(rows, -1)[row, 0])
        columns = [js.joint_names.index(name) for name in self.planner.joint_names]
        path = js.position.detach().cpu().numpy().reshape(rows, -1, len(js.joint_names))[row, :count][:, columns]
        return Trajectory(True, path.astype(float))

    def _validated_path(self, path, position, quaternion, planned_start, bounds, limits, step_budget):
        """plan()'s checks of a found trajectory, shared with reachable(). Raises TcpPlanningError."""
        path = np.array(path, float)
        if len(path) < 2 or not np.isfinite(path).all() or np.max(np.abs(path[0]-planned_start)) > 1e-4:
            raise TcpPlanningError('cuRobo returned an invalid trajectory or initial state')
        path[0] = planned_start
        model_limits = self.planner.trajopt_solver.transition_model.max_velocity.detach().cpu().numpy().reshape(-1)
        path, complete, _, _ = retime_path(
            path, self._fk, self.session.control_dt, limits, model_limits, step_budget,
            self.session.config.control_economy)
        if np.any(path < bounds[:, 0]-1e-6) or np.any(path > bounds[:, 1]+1e-6):
            raise TcpPlanningError('Generated path exceeds embodiment joint bounds')
        path = np.clip(path, bounds[:, 0], bounds[:, 1])
        dense = densify(path)
        if not bool(self.checker.validate_trajectory(self._state(np.array(dense)[None]).position).all().item()):
            raise _diagnosable(TcpPlanningError('Generated path violates self-collision or joint bounds'))
        p, q = self._fk(path)
        speed_ratio = _speed_ratio(path, p, q, self.session.control_dt, limits,
                                   np.minimum(model_limits, limits['joint_rad_s']))
        if speed_ratio > 1+1e-6:
            raise TcpPlanningError('Validated path exceeds TCP or model joint speed limits')
        end_p = float(np.linalg.norm(p[-1]-position))
        end_r = float((Rotation.from_quat(q[-1, [1, 2, 3, 0]])
                       * Rotation.from_quat(np.asarray(quaternion)[[1, 2, 3, 0]]).inv()).magnitude())
        interface = self.session.interface
        if complete and (end_p > interface.position_tolerance or end_r > interface.rotation_tolerance):
            raise TcpPlanningError('Planned FK endpoint misses the requested TCP goal')
        return {'path': path, 'complete': complete, 'tcp_positions': p,
                'joint_speed_limits': np.minimum(model_limits, limits['joint_rad_s'])}

    def _batched_goal_ik(self, positions, quaternions, start):
        """plan_pose's goal IK alone (no trajectory) for every pose from ``start``, its attempts as plan_pose's:
        (solved: N bools, best-ranked joint solution per pose). For the multi-arm diagnosis."""
        success = np.zeros(len(positions), bool)
        best = np.zeros((len(positions), len(start)))
        pending = np.arange(len(positions))
        for seeds in self._ik_seed_blocks():
            ok, solution = self._goal_ik(positions[pending], quaternions[pending], start, seeds, self._ik_batch())
            solved = ok.any(axis=1)
            success[pending] = solved
            best[pending] = np.asarray(solution[:, 0].detach().cpu().numpy(), float).reshape(len(pending), -1)
            pending = pending[~solved]
            if not len(pending):
                break
        return success, best

    def _batched_plan_pose(self, positions, quaternions, start, measured):
        """plan()'s cuRobo solve (_plan_pose) for every goal at once from one ``start``. Returns solve, where
        solve(rows) -> {row: None (no goal IK) or Trajectory}, each the outcome plan_pose gives that goal alone.
        cuRobo's L-BFGS runs a fixed number of iterations per goal, so goals in a batch do not affect each other; the
        finetune pass is the one coupling, undone by _trajopt_rows."""
        trajopt, costs = self._batch_trajopt()
        seeds = self._ik_seed_blocks()
        solver = self._ik_batch()
        progress = np.linspace(0, 1, trajopt.horizon)
        references = [reference_poses(measured, p, q, progress) for p, q in zip(positions, quaternions)]
        reference_p = np.stack([r[0] for r in references])
        reference_q = np.stack([r[1] for r in references])

        def solve(rows):
            outcomes = dict.fromkeys(rows)
            pending = list(rows)
            for attempt in range(PLAN_ATTEMPTS):
                if not pending:
                    break
                ok, solutions = self._goal_ik(positions[pending], quaternions[pending], start, seeds[attempt], solver)
                solved = [k for k in range(len(pending)) if ok[k].any()]  # plan_pose: no goal IK, next attempt
                for chunk in range(0, len(solved), TRAJOPT_BATCH):
                    ks = solved[chunk:chunk+TRAJOPT_BATCH]
                    outcomes.update(self._trajopt_rows(
                        trajopt, costs, [pending[k] for k in ks], solutions[ks], positions, quaternions, start,
                        reference_p, reference_q))
                pending = [row for row in pending if outcomes[row] is None or not outcomes[row].found]
            return outcomes
        return solve

    def _trajopt_rows(self, trajopt, costs, rows, seeds, positions, quaternions, start, reference_p, reference_q):
        """One batched trajectory optimisation, as plan_pose runs it for each goal of ``rows`` alone: {row: Trajectory}.
        The finetune pass runs for the whole batch when any goal's first pass succeeded, while a lone goal stops after
        a failed first pass, so a goal whose first pass failed is reported as not found."""
        import torch
        size = TRAJOPT_BATCH
        index = np.r_[rows, np.full(size-len(rows), rows[0])]  # padded with the first goal, its rows dropped
        reference = self._goal(reference_p[index], reference_q[index], size)
        seed = torch.cat([seeds, seeds[:1].expand(size-len(rows), -1, -1)]).contiguous()
        first_pass = []
        get_result = trajopt._get_result

        def recorded(*args, **kwargs):
            result = get_result(*args, **kwargs)
            if not first_pass:
                first_pass.append(result.success.reshape(size, -1).any(dim=-1).clone())
            return result
        for cost in costs:
            cost.set_reference(reference)
        trajopt._get_result = recorded
        try:
            result = trajopt.solve_pose(self._goal(positions[index], quaternions[index], size),
                                        self._state(np.repeat(start[None], size, axis=0)), seed_config=seed,
                                        **PLAN_TRAJOPT)
        except Exception as error:  # a CUDA failure or a solver crash: infrastructure (solver_failure)
            raise solver_failure('cuRobo solve failed', error) from error
        finally:
            del trajopt._get_result
            for cost in costs:
                cost.reference = None
        alone = first_pass[0].cpu().numpy()
        out = {}
        for k, row in enumerate(rows):
            outcome = self._trajectory(result, k)
            out[row] = outcome if alone[k] else Trajectory(False)
        return out

    # The batched goal IK reproduces plan_pose's per goal: every pose of an attempt gets the random LM seeds a lone
    # plan_pose draws in that attempt after reset_seed() (_ik_seed_blocks), and the exit_early decision is made per
    # pose (_goal_ik).

    def _ik_seed_blocks(self):
        """Per IK attempt, the random LM seeds plan_pose's goal IK draws in that attempt after planner.reset_seed()."""
        self.planner.reset_seed()
        lm = self.planner.ik_solver.seed_ik_solver
        if lm is None or not self.planner.ik_solver.config.use_lm_seed:
            raise TcpPlanningError('cuRobo IK without its LM seed solver is not supported by reachability')
        count = lm.config.num_seeds - 1  # the first seed is the planning start
        return [lm.act_sample_gen.get_samples(count, bounded=True).view(count, -1) for _ in range(PLAN_ATTEMPTS)]

    def _ik_batch(self):
        """The batched goal-IK solver (plan()'s IK settings, batch MAX_REACHABILITY_POSES; its LM seed stage and
        exit_early decision are run by _goal_ik), built from a configuration of its own (see _batch_trajopt)."""
        if self.batch_ik is None:
            from curobo.inverse_kinematics import InverseKinematics
            from curobo.motion_planner import MotionPlannerCfg
            config = MotionPlannerCfg.create(**self._planner_cfg, max_batch_size=MAX_REACHABILITY_POSES)
            self.batch_ik = InverseKinematics(config.ik_solver_config, self.planner.scene_collision_checker)
            self.batch_ik.config.use_lm_seed = self.batch_ik.config.exit_early = False
        return self.batch_ik

    def _batch_trajopt(self):
        """The batched trajectory optimiser (plan()'s trajopt settings, batch TRAJOPT_BATCH) and its temporal costs.
        It gets a configuration of its own because building a cuRobo solver rescales the configuration's cost weights
        in place."""
        if self.batch_trajopt is None:
            from curobo._src.solver.solver_trajopt import TrajOptSolver
            from curobo.motion_planner import MotionPlannerCfg
            from .temporal_pose_cost import install_temporal_costs
            config = MotionPlannerCfg.create(**self._planner_cfg, max_batch_size=TRAJOPT_BATCH)
            solver = TrajOptSolver(config.trajopt_solver_config, self.planner.scene_collision_checker)
            self.batch_trajopt = (solver, install_temporal_costs(solver))
        return self.batch_trajopt

    def _release_batch_trajopt(self):
        if self.batch_trajopt is not None:
            import gc
            import torch
            self.batch_trajopt[0].destroy()
            self.batch_trajopt = None
            gc.collect()  # cuRobo's solver objects hold reference cycles
            torch.cuda.empty_cache()

    def _goal_ik(self, positions, quaternions, start, seeds, solver):
        """One goal-IK attempt for M poses from ``start``, as planner.ik_solver.solve_pose does it for each alone with
        ``seeds`` as its sampler's draws: (success: M x trajopt-seeds bools, the ranked solutions: M x trajopt-seeds x
        dof tensor), as plan_pose passes them to the trajectory optimisation. Every solve is given exactly
        MAX_REACHABILITY_POSES problems (the rows past M repeat the first pose and are dropped): cuRobo's own padding
        of a smaller batch leaves the start state's jerk unpadded, and one size keeps its buffers allocated once."""
        import torch
        main = self.planner.ik_solver.config
        count, keep = len(positions), self.planner.trajopt_solver.config.num_seeds  # plan_pose's return_seeds

        def padded(rows):
            rows = np.r_[rows, np.full(MAX_REACHABILITY_POSES-len(rows), rows[0])]
            return (self._goal(positions[rows], quaternions[rows], MAX_REACHABILITY_POSES),
                    self._state(np.repeat(start[None], MAX_REACHABILITY_POSES, axis=0)))
        try:
            goal, current = padded(np.arange(count))
            seed = torch.cat([current.position.view(MAX_REACHABILITY_POSES, 1, -1),
                              seeds[None].expand(MAX_REACHABILITY_POSES, -1, -1)], dim=1).contiguous()
            lm = _lm_per_goal_exit(solver.seed_ik_solver, lambda: solver.seed_ik_solver.solve_batch(
                goal_tool_poses=goal, current_state=current, seed_config=seed, return_seeds=main.num_seeds))
            lm_seeds = lm.js_solution.position.view(MAX_REACHABILITY_POSES, main.num_seeds, -1)[:count]
            ik = solver.solve_pose(goal, current_state=current, return_seeds=keep, run_optimizer=False,
                                   seed_config=torch.cat([lm_seeds, lm_seeds[:1].expand(
                                       MAX_REACHABILITY_POSES-count, -1, -1)]).contiguous())
            success, solution = ik.success[:count].clone(), ik.solution[:count].clone()
            # solve_pose's exit_early, per goal: the optimiser refines the LM seeds unless enough already succeed.
            refine = (torch.count_nonzero(success, dim=-1) < main.exit_early_batch_success_threshold
                      if main.exit_early else torch.ones(count, dtype=torch.bool, device=success.device))
            index = torch.nonzero(refine).view(-1)
            if len(index):
                rows = index.cpu().numpy()
                goal, current = padded(rows)
                chosen = lm_seeds[index]
                ik = solver.solve_pose(goal, current_state=current, return_seeds=keep, seed_config=torch.cat(
                    [chosen, chosen[:1].expand(MAX_REACHABILITY_POSES-len(rows), -1, -1)]).contiguous())
                success[index], solution[index] = ik.success[:len(rows)], ik.solution[:len(rows)]
        except Exception as error:  # a CUDA failure or a solver crash: infrastructure (solver_failure)
            raise solver_failure('cuRobo IK failed', error) from error
        return (np.asarray(success.detach().cpu().numpy(), bool).reshape(count, -1),
                solution.reshape(count, keep, -1))

    def _no_trajectory(self, clamped):
        return self._failure(f"cuRobo did not find a feasible TCP trajectory for the full pose with a "
                             f"{len(self.model['arm_joint_names'])}-joint arm; position reachability does not "
                             'guarantee the requested orientation is feasible', clamped)

    def plan(self, position, quaternion, *, state, limits, step_budget, recover_start=True):
        """The joint path of a TCP move from ``state``. A start that needs recovering (start_outside_limits
        'recover', beyond its clamp) is not planned: with recover_start, TcpPlanningError 'start_recovery_required'
        whose details['start_recovery'] carries the recovery's checked, retimed joint path (move_tcp executes it and
        plans again from the new state, with recover_start=False); without, start_outside_joint_limits. On a
        multi-arm model a failed plan is diagnosed (_diagnose_arm_arm): arm_arm_collision when the other arms are
        what made it fail. reachable() decides with the same steps (see there); a change to them changes both."""
        if step_budget < 1:
            raise TcpPlanningError('No control steps remain', 'control_step_budget')
        self._ready()
        planned_start, clamped, bounds, measured, recovery = self._start(state)
        exit_path = None
        if recovery is not None and recovery.get('self_collision_exit'):
            # a start in self-collision: planned from its collision-free target, as reachable() checks it, with the
            # straight move there prepended to the plan
            exit_path = self._recovery_path(recovery, limits, step_budget)
            p, q = self._fk(planned_start[None])
            measured, step_budget = np.r_[p[0], q[0]], step_budget-(len(exit_path)-1)
            if step_budget < 1:
                raise TcpPlanningError('No control steps remain', 'control_step_budget')
        elif recovery is not None:
            if not recover_start:
                raise self._failure(
                    'The measured start is still outside the joint limits after the motion back inside them '
                    '(contact may be holding the arm there); it was not planned.', clamped,
                    extra={'start_recovery': _public_recovery(recovery)})
            path = self._recovery_path(recovery, limits, step_budget)
            raise TcpPlanningError(
                f"The measured start is outside the joint limits ({recovery['summary']}); move_tcp moves these joints "
                'back inside them first.', 'start_recovery_required',
                {'start_recovery': {**_public_recovery(recovery), 'path': path.tolist()}})
        try:
            plan = self._plan(position, quaternion, planned_start, clamped, bounds, measured, limits, step_budget)
            if exit_path is None:
                return plan
            return TcpPlan(np.vstack([exit_path, plan.joints[1:]]), plan.complete,
                           {**plan.details, 'start_recovery': {**_public_recovery(recovery),
                                                               'path_steps': len(exit_path)-1}})
        except TcpPlanningError as error:
            if not getattr(error, 'arm_diagnosable', False) or not self.model.get('arms'):
                raise
            try:
                contact = self._diagnose_arm_arm(position, quaternion, planned_start, state, limits, step_budget)
            except TcpPlanningError:
                contact = None
            if contact is None:
                error.details['arm_arm_diagnosis'] = {'arm_arm_collision': False}
                raise
            raise TcpPlanningError(
                f"{_contact_text(contact, capital=True)}: with the other arm ignored the planner finds "
                f"{'a goal configuration' if contact['at'] == 'goal' else 'a path'}, so the other arm is in the way. "
                'Move it away first, or choose a goal and approach clear of it.', 'arm_arm_collision',
                {**error.details, 'arm_arm_collision': contact,
                 'arm_arm_diagnosis': {'arm_arm_collision': True,
                                       'diagnosed_failure': {'reason': error.reason, 'error': str(error)}}}) from error

    def _plan(self, position, quaternion, planned_start, clamped, bounds, measured, limits, step_budget):
        progress = np.linspace(0, 1, self.planner.trajopt_solver.horizon)
        rp, rq = reference_poses(measured, position, quaternion, progress)
        reference = self._goal(rp, rq)
        for cost in self.costs:
            cost.set_reference(reference)
        try:
            outcome = self._trajectory(self._plan_pose(position, quaternion, planned_start))
        except Exception as error:  # a CUDA failure or a solver crash: infrastructure (solver_failure)
            raise solver_failure('cuRobo solve failed', error) from error
        finally:
            for cost in self.costs:
                cost.reference = None
        if outcome is None or not outcome.found:
            raise _diagnosable(self._no_trajectory(clamped))
        checked = self._validated_path(outcome.path, position, quaternion, planned_start, bounds, limits, step_budget)
        return TcpPlan(checked['path'], checked['complete'], {
            # move_tcp(speed_m_s=) retimes along the path's TCP arc length (popped there, not reported)
            'path_tcp_positions': checked['tcp_positions'].tolist(),
            'path_joint_speed_limits': checked['joint_speed_limits'].tolist()})

    def _plan_pose(self, position, quaternion, planned_start):
        """cuRobo's plan_pose for one goal as plan() runs it; reachable() reproduces it in batch
        (_batched_plan_pose)."""
        self.planner.reset_seed()
        return self.planner.plan_pose(self._goal(position, quaternion), self._state(planned_start[None]),
                                      max_attempts=PLAN_ATTEMPTS, enable_graph_attempt=NO_GRAPH_ATTEMPT)

    def _solo(self):
        from .planner_service import planner_spec, session_view, spec_key
        # the solo planner retimes without control_economy
        spec = {**planner_spec(self.session, solo_model(self.model)), 'control_economy': None}
        key = spec_key(spec)
        planner = SOLO_PLANNERS.pop(key, None) or CuroboTcpPlanner(session_view(spec))
        SOLO_PLANNERS[key] = planner
        while len(SOLO_PLANNERS) > SOLO_PLANNER_CACHE:
            SOLO_PLANNERS.pop(next(iter(SOLO_PLANNERS))).close()
        planner._ready()
        return planner

    def _diagnose_arm_arm(self, position, quaternion, planned_start, state, limits, step_budget):
        """Whether the other arms made a failed plan fail, by re-running the failed stage without them: the goal IK
        (as reachable() runs it); if it fails, the solo goal IK (the other arms ignored) and the other-arm contact
        of its solution (at='goal'); if it succeeds, the solo plan, and the first configuration along its densely
        sampled path whose spheres meet another arm's (at='path', path_fraction). Returns the contact or None (not
        attributable to the other arms)."""
        position = np.asarray(position, float).reshape(1, 3)
        quaternion = np.asarray(quaternion, float).reshape(1, 4)
        solved, _ = self._batched_goal_ik(position, quaternion, planned_start)
        if not solved[0]:
            solved, best = self._solo()._batched_goal_ik(position, quaternion, planned_start)
            contact = self._arm_contacts(best)[0] if solved[0] else None
            return None if contact is None else {**contact, 'at': 'goal'}
        try:
            plan = self._solo().plan(position[0], quaternion[0], state=state, limits=limits,
                                     step_budget=step_budget, recover_start=False)
        except TcpPlanningError:
            return None
        dense = densify(plan.joints)
        for index, contact in enumerate(self._arm_contacts(dense)):
            if contact is not None:
                return {**contact, 'at': 'path', 'path_fraction': round(index/max(1, len(dense)-1), 3)}
        return None

    def _cross_arm_pairs(self):
        """cuRobo's self-collision sphere pairs (the pairs its check uses, with its padding) between a sphere of the
        planned arm and one of another arm: (planned-arm sphere indices, other-arm sphere indices, their paddings,
        the link of each, the other arm of each)."""
        if self._arm_pairs is None:
            import torch
            kinematics = self.planner.kinematics
            config, params = kinematics.get_self_collision_config(), kinematics.kinematics_config
            link_names = {index: name for name, index in params.link_name_to_idx_map.items()}
            sphere_links = [link_names[int(i)] for i in params.link_sphere_idx_map.detach().cpu().reshape(-1).tolist()]
            planned = self.model['planned_arm']
            side_of = {link: side for side, arm in self.model['arms'].items() for link in arm['collision_links']}
            own, other = [], []
            for i, j in config.collision_pairs.detach().cpu().long().tolist():
                a, b = side_of.get(sphere_links[i]), side_of.get(sphere_links[j])
                if a == planned and b not in (None, planned):
                    own.append(i), other.append(j)
                elif b == planned and a not in (None, planned):
                    own.append(j), other.append(i)
            padding = config.sphere_padding.detach().reshape(-1)
            own_t = torch.as_tensor(own, dtype=torch.long, device=padding.device)
            other_t = torch.as_tensor(other, dtype=torch.long, device=padding.device)
            self._arm_pairs = (own_t, other_t, padding[own_t], padding[other_t],
                               [sphere_links[i] for i in own], [sphere_links[j] for j in other],
                               [side_of[sphere_links[j]] for j in other])
        return self._arm_pairs

    def _arm_contacts(self, joints):
        """Per configuration of the planned arm (rows of ``joints``): the deepest-penetrating sphere pair between the
        planned arm and another arm, as cuRobo's self-collision check measures it (radius plus padding, the pairs
        it checks, spheres with a negative radius off), as {arm, link, other_arm, other_link, penetration_m}; None
        when no such pair penetrates."""
        import torch
        own, other, pad_own, pad_other, own_links, other_links, other_sides = self._cross_arm_pairs()
        joints = np.asarray(joints, float).reshape(-1, len(self.model['arm_joint_names']))
        if not len(own) or not len(joints):
            return [None]*len(joints)
        out = []
        for chunk in range(0, len(joints), 256):
            spheres = self.planner.compute_kinematics(self._state(joints[chunk:chunk+256])).robot_spheres
            spheres = spheres.detach().reshape(-1, spheres.shape[-2], 4)
            a, b = spheres[:, own], spheres[:, other]
            ra, rb = a[..., 3]+pad_own, b[..., 3]+pad_other
            depth = ra+rb-torch.linalg.norm(a[..., :3]-b[..., :3], dim=-1)
            depth = torch.where((ra >= 0) & (rb >= 0), depth, torch.full_like(depth, -float('inf')))
            value, index = depth.max(dim=1)
            for v, k in zip(value.cpu().tolist(), index.cpu().tolist()):
                out.append(None if not v > 0 else _contact(self.model['planned_arm'], own_links[k],
                                                           other_sides[k], other_links[k], v))
        return out

    def _self_collision(self, joints):
        """Per configuration of the planned arm: whether cuRobo's self-collision check (other arms included) fails,
        joint limits not checked (a recovery starts outside them)."""
        return self._self_collision_cost(joints) > 0

    def _self_collision_cost(self, joints):
        """Per configuration: cuRobo's self-collision cost (summed sphere penetration; 0 = free)."""
        import torch
        q = torch.as_tensor(np.ascontiguousarray(joints), device=self.device.device, dtype=self.device.dtype)[None]
        self.checker.setup_batch_tensors(1, q.shape[1])
        distance = self.checker.get_self_collision(self.checker.get_kinematics(q).robot_spheres)
        return distance.detach().reshape(q.shape[1], -1).sum(dim=-1).double().cpu().numpy()

    def _self_collision_exit(self, start, planned_start, bounds, names):
        """The recovery (start_recovery()'s form, 'self_collision_exit': True) of a start inside the joint limits but in
        self-collision: the straight move from the measured start down the self-collision cost's finite-difference
        gradient to SELF_COLLISION_EXIT_MARGIN_RAD past its first free sample, inside the joint limits; None when
        none lies within SELF_COLLISION_EXIT_MAX_RAD (or the move does not only leave the collision)."""
        n, eps = len(planned_start), 1e-3
        cost = self._self_collision_cost(planned_start[None] + np.vstack([np.eye(n), -np.eye(n)])*eps)
        gradient = (cost[:n]-cost[n:])/(2*eps)
        if not np.linalg.norm(gradient) > 0:
            return None
        direction = -gradient/np.linalg.norm(gradient)
        low, high = bounds[:, 0]+START_LIMIT_MARGIN_RAD, bounds[:, 1]-START_LIMIT_MARGIN_RAD
        steps = np.arange(1, round(SELF_COLLISION_EXIT_MAX_RAD/SELF_COLLISION_EXIT_STEP_RAD)+1)*SELF_COLLISION_EXIT_STEP_RAD
        free = ~self._self_collision(np.clip(planned_start+steps[:, None]*direction, low, high))
        if not free.any():
            return None
        target = np.clip(planned_start+(steps[int(np.argmax(free))]+SELF_COLLISION_EXIT_MARGIN_RAD)*direction, low, high)
        joints = {name: {'from_rad': float(start[i]), 'to_rad': float(target[i])}
                  for i, name in enumerate(names) if abs(target[i]-start[i]) > START_LIMIT_MARGIN_RAD}
        recovery = {'joints': joints, 'target': target.tolist(), 'margin_rad': SELF_COLLISION_EXIT_MARGIN_RAD,
                    'summary': 'start in self-collision; ' + ', '.join(
                        f"{name} {v['from_rad']:.3f} -> {v['to_rad']:.3f} rad" for name, v in joints.items()),
                    'start': np.asarray(start, float).tolist(), 'self_collision_exit': True}
        try:
            self._check_recovery(recovery)
        except TcpPlanningError:
            return None
        return recovery

    def _check_recovery(self, recovery):
        """Refuse (start_outside_joint_limits) a recovery whose straight joint-space motion, sampled every 5 mrad, is
        in self-collision or (multi-arm) meets another arm. A measured start already in cuRobo's self-collision (its
        spheres are conservative, and the simulator let the arm get there) is accepted when the motion only leaves
        it: the colliding samples are a run from the start, and every sample after the first free one is free."""
        dense = densify(np.array([recovery['start'], recovery['target']]))
        colliding = self._self_collision(dense)
        leaving = int(np.argmin(colliding)) if colliding[0] else 0  # samples moving out of a collision at the start
        recovery['start_in_self_collision'] = bool(colliding[0])
        hit = np.flatnonzero(colliding[leaving:]) + leaving if not colliding.all() else np.array([len(dense)-1])
        if not len(hit):
            return
        index = int(hit[0])
        contact = self._arm_contacts(dense[index:index+1])[0] if self.model.get('arms') else None
        what = _contact_text(contact) if contact else 'the arm would collide with itself'
        raise TcpPlanningError(
            f"The measured start is outside the joint limits ({recovery['summary']}) and the motion back inside them "
            f'is not collision-free ({what}, at {index/(len(dense)-1):.0%} of it); nothing was recovered or planned.',
            'start_outside_joint_limits',
            {'start_recovery': _public_recovery(recovery), 'start_recovery_feasible': False,
             'start_recovery_collision': contact or 'self_collision'})

    def _recovery_path(self, recovery, limits, step_budget):
        """The recovery's straight joint-space path from the measured start to its target, retimed like a plan
        (TCP and joint speed limits, control_dt); every row a control step, the first the measured start."""
        start, target = np.asarray(recovery['start'], float), np.asarray(recovery['target'], float)
        model_limits = self.planner.trajopt_solver.transition_model.max_velocity.detach().cpu().numpy().reshape(-1)
        path, complete, _, required = retime_path(np.array([start, target]), self._fk, self.session.control_dt,
                                                  limits, model_limits, step_budget)
        if not complete:
            raise TcpPlanningError(
                (f"The measured start is in self-collision ({recovery['summary']}); moving out of it "
                 if recovery.get('self_collision_exit') else
                 f"The measured start is outside the joint limits ({recovery['summary']}); moving back inside them ")
                + f'needs {required} control steps and only {step_budget} remain.', 'control_step_budget',
                {'start_recovery': _public_recovery(recovery)})
        path[0] = start
        return path

    @staticmethod
    def _failure(message, clamped, extra=None):
        # A start beyond the clamp cap (extra given) is refused outright: start_outside_joint_limits.
        # A clamped start that then fails to plan is an ordinary planning failure (tcp_path_unavailable);
        # the message says which joints sit at which limit, since a goal that needs them to move further
        # that way has no solution from here.
        if not clamped:
            return TcpPlanningError(message)
        if extra:
            joints = ', '.join(f"{n} {v['measured_rad']:.4f} rad (limit {v['limit_rad'][0]:.4f}..{v['limit_rad'][1]:.4f})"
                               for n, v in clamped.items())
            return TcpPlanningError(
                f'{message} The measured start was outside the joint limits ({joints}).',
                'start_outside_joint_limits', {'start_joints_clamped': clamped, **extra})
        joints = ', '.join(f"{n} at its {v['side']} limit ({v['measured_rad']:.4f} rad, limit "
                           f"{v['limit_rad'][0 if v['side'] == 'lower' else 1]:.4f})" for n, v in clamped.items())
        return TcpPlanningError(
            f'{message} At the start, {joints}: a goal that needs these joints to move further past that limit '
            'is infeasible from this configuration; a goal that moves them back inside is not affected '
            '(for the last wrist joint, the same parallel-jaw grasp with the gripper yaw turned by 180 degrees '
            'turns it the other way).',
            'tcp_path_unavailable', {'start_joints_at_limit': clamped})


def get_tcp_planner(session):
    return session._curobo_tcp_planner


def curobo_robot_configs() -> Path:
    """cuRobo's robot configs (content/configs/robot): from the curobo package, else from
    PRIME_CUROBO_ROBOT_CONFIGS (a simulator Python without cuRobo, planning over the planner service)."""
    try:
        import curobo
    except ImportError:
        directory = os.environ.get("PRIME_CUROBO_ROBOT_CONFIGS")
        if not directory:
            raise RuntimeError("no cuRobo in this Python and PRIME_CUROBO_ROBOT_CONFIGS is not set") from None
        return Path(directory)
    return Path(curobo.__file__).parent / "content/configs/robot"
