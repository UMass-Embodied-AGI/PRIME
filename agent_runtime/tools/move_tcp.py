import math
import numpy as np
from scipy.spatial.transform import Rotation
from ..model_state import target_rpy_deg
from ..motion.curobo import get_tcp_planner, TcpPlanningError
from ..protocol import ToolResult


def execute_start_recovery(session, names, recovery):
    """Execute the planner's start recovery (joints outside the planning limits back inside) through move_tcp's control
    path, then hold its last command until the arm is still (at most one second). Returns (report, reward, complete)."""
    interface, robot = session.interface, session.robot
    path = np.asarray(recovery['path'], float)
    reward, executed, settling = 0.0, 0, 0
    for point in path[1:]:
        if not session.can_step():
            break
        targets = {**interface.targets, **dict(zip(names, point.tolist()))}
        reward += session.step(interface.action(targets))
        interface.targets = targets
        executed += 1
    stable, required = 0, max(1, math.ceil(.1/session.control_dt))
    for _ in range(max(1, math.ceil(1.0/session.control_dt)) if executed == len(path)-1 else 0):
        if not session.can_step():
            break
        reward += session.step(interface.action(interface.targets))
        settling += 1
        velocity = robot.state()['joint_velocity']
        stable = stable+1 if all(abs(velocity.get(n, float('inf'))) < .02 for n in names) else 0
        if stable >= required:
            break
    measured = robot.state()['joint_position']
    complete = executed == len(path)-1
    report = {'joints': recovery['joints'], 'margin_rad': recovery['margin_rad'],
              'summary': recovery['summary'], 'path_steps': len(path)-1, 'executed_path_steps': executed,
              'settling_steps': settling, 'complete': complete,
              'measured_after_rad': {n: float(measured[n]) for n in recovery['joints']}}
    return report, reward, complete


def tcp_speed_limits(interface):
    return dict(translation_m_s=interface.max_translation_speed,
                rotation_rad_s=interface.max_rotation_speed,
                joint_rad_s=interface.max_joint_speed)


# code.move_tcp_speed: the peak TCP acceleration of each half-cosine speed ramp of a speed-set move.
SPEED_RAMP_ACCEL_M_S2 = 4.0


def retime_to_speed(start, path, xyz, speed, dt, joint_limits, translation_limit):
    """Resample the joint path (``start`` then ``path``) along its TCP arc length (``xyz``, the planner's FK) to ramp up
    from rest (half-cosine), move at ``speed`` m/s and ramp down to rest. Returns (path without the start, timing);
    the path is None, with a refusal in the timing, when the move is too short for both ramps or a joint or TCP
    speed limit would be exceeded."""
    full = np.vstack((start, path))
    xyz = np.asarray(xyz, float)
    s = np.concatenate(([0.], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))))
    length = float(s[-1])
    accel = SPEED_RAMP_ACCEL_M_S2
    ramp_t = math.pi*speed/(2*accel)   # a half-cosine ramp from rest to speed with peak acceleration accel
    ramp_d = speed*ramp_t/2
    timing = {'requested_speed_m_s': float(speed), 'distance_m': length, 'ramp_distance_m': ramp_d,
              'cruise_start_m': ramp_d, 'cruise_end_m': length-ramp_d}
    if speed > translation_limit+1e-9:
        timing.update(refusal='speed_too_high', max_speed_m_s=float(translation_limit))
        return None, timing
    if length < 2*ramp_d:
        # the fastest speed whose two ramps fit: 2 * pi v^2/(4a) = length
        timing.update(refusal='distance_too_short', minimum_distance_m=2*ramp_d,
                      max_speed_m_s=math.sqrt(2*accel*length/math.pi))
        return None, timing
    cruise_t = (length-2*ramp_d)/speed
    total = 2*ramp_t+cruise_t
    steps = max(1, int(math.ceil(total/dt-1e-9)))
    t = np.minimum(np.arange(steps+1)*dt, total)
    def ramp_distance(tau):   # distance covered tau seconds into an up-ramp
        return speed/2*(tau-ramp_t/math.pi*np.sin(math.pi*tau/ramp_t))
    target = np.where(t < ramp_t, ramp_distance(np.minimum(t, ramp_t)),
                      np.where(t <= ramp_t+cruise_t, ramp_d+speed*(t-ramp_t),
                               length-ramp_distance(np.maximum(total-t, 0.))))
    target[-1] = length
    index_of = np.arange(len(full), dtype=float)
    if len(full) >= 3:
        from scipy.interpolate import CubicSpline, PchipInterpolator
        monotone = np.maximum.accumulate(s)+1e-12*index_of   # strictly increasing for the inverse map
        index = PchipInterpolator(monotone, index_of)(np.clip(target, 0., monotone[-1]))
        out = CubicSpline(index_of, full, axis=0, bc_type='clamped')(index)
    else:
        index = np.interp(target, s, index_of)
        out = np.stack([np.interp(index, index_of, full[:, j]) for j in range(full.shape[1])], axis=1)
    out[-1] = full[-1]
    out_xyz = np.stack([np.interp(index, index_of, xyz[:, j]) for j in range(3)], axis=1)
    tcp_speed = np.linalg.norm(np.diff(out_xyz, axis=0), axis=1)/dt
    joint_ratio = float(np.max(np.abs(np.diff(out, axis=0))/dt/np.asarray(joint_limits)[None]))
    timing.update(motion_seconds=steps*dt, ramp_seconds=ramp_t, planned_peak_tcp_speed_m_s=float(tcp_speed.max()),
                  joint_speed_ratio=joint_ratio, cruise_steps=[int(math.ceil(ramp_t/dt)), int((ramp_t+cruise_t)/dt)])
    if joint_ratio > 1+1e-6:
        timing.update(refusal='speed_too_high', max_speed_m_s=float(speed/joint_ratio))
        return None, timing
    return out[1:], timing


def servo_lead_seconds(session, names):
    """Per joint, the velocity lag of the simulated position servo: an affine-bias actuator (force = kp*ctrl - kp*q -
    kv*qdot) plus joint damping d follows a constant joint velocity w with a steady position lag of (kv+d)/kp * w. None
    when the session has no MuJoCo model with such actuators for every joint (then no feedforward)."""
    try:
        model = session.env.context.engine.model
        lead = []
        for name in names:
            joint = model.joint(name).id
            actuators = [a for a in range(model.nu) if int(model.actuator_trntype[a]) == 0
                         and int(model.actuator_trnid[a, 0]) == joint]
            if len(actuators) != 1:
                return None
            a = actuators[0]
            kp, kv = float(model.actuator_gainprm[a, 0]), -float(model.actuator_biasprm[a, 2])
            if kp <= 0 or abs(float(model.actuator_biasprm[a, 1])+kp) > 1e-6*kp or kv < 0:
                return None
            lead.append((kv+float(model.dof_damping[model.jnt_dofadr[joint]]))/kp)
        return np.asarray(lead)
    except Exception:
        return None


def velocity_feedforward(start, path, dt, lead):
    """Command each point ahead of the reference by lead * (its reference joint velocity), so a servo whose position
    lags a constant velocity by lead * velocity moves at the reference speed. The last point (at rest) is unchanged."""
    full = np.vstack((start, path))
    velocity = np.gradient(full, dt, axis=0)
    velocity[-1] = 0.
    return (full+velocity*np.asarray(lead)[None])[1:]


def move_tcp(session, position, rpy_deg=None, speed_m_s=None):
    """Plan a cuRobo path to the TCP pose (rpy_deg None: keep the measured orientation), execute it one control step
    per point, then hold the final command until the arm settles (at most two seconds). speed_m_s
    (code.move_tcp_speed): ramp up, move at this TCP speed along the straight line, ramp down; None keeps the
    planner's own timing."""
    if speed_m_s is not None and (isinstance(speed_m_s, bool) or not isinstance(speed_m_s, (int, float))
                                  or not math.isfinite(speed_m_s) or speed_m_s <= 0):
        raise ValueError('speed_m_s must be a positive number of metres per second')
    interface, robot = session.interface, session.robot
    state = robot.state()
    angles = target_rpy_deg(state, rpy_deg)
    try:
        position, angles = np.asarray(position,float), np.asarray(angles,float)
    except (TypeError, ValueError):  # e.g. a dict for position: rejected as an invalid call
        raise ValueError('position and rpy_deg must each be a list of three numbers') from None
    if position.shape!=(3,) or angles.shape!=(3,) or not np.isfinite(position).all() or not np.isfinite(angles).all():
        raise ValueError('position and rpy_deg must each contain three finite values')
    orientation = Rotation.from_euler('xyz',angles,degrees=True)
    quaternion = orientation.as_quat()[[3,0,1,2]].tolist()
    names = [name for name in robot.joint_names if name != 'gripper_width']
    limits = tcp_speed_limits(interface)
    remaining = max(0,session.config.max_control_steps-session.control_steps)
    began, reward = session.control_steps, 0.0
    # A start outside the planning joint limits that the embodiment recovers from (start_outside_limits 'recover'):
    # the recovery is executed first, then the move is planned from where it left the arm (once).
    recovery = None
    try:
        planner = get_tcp_planner(session)
        try:
            plan = planner.plan(position, quaternion, state=state, limits=limits, step_budget=remaining)
        except TcpPlanningError as error:
            if error.reason != 'start_recovery_required':
                raise
            recovery, reward, complete = execute_start_recovery(session, names, error.details['start_recovery'])
            if not complete or session.status != 'running':
                result = session.result(began, reward)
                result.ok = False
                if result.reason == 'completed':
                    result.reason = 'start_recovery_incomplete'
                result.details.update(start_recovery=recovery, requested_position=position.tolist(),
                                      requested_rpy_deg=angles.tolist(), frame='robot_base', target_reached=False,
                                      error='The motion moving the joints back inside their limits was not completed; '
                                            'the TCP move was not planned or executed.')
                return result
            state = robot.state()
            remaining = max(0,session.config.max_control_steps-session.control_steps)
            plan = planner.plan(position, quaternion, state=state, limits=limits, step_budget=remaining,
                                recover_start=False)
        path, complete = plan.joints[1:], plan.complete
    except TcpPlanningError as error:
        pose = np.asarray(state['tcp_pose'])
        details = {
            **error.details,
            'planner': 'cuRobo', 'requested_position': position.tolist(),
            'requested_rpy_deg': angles.tolist(), 'frame': 'robot_base',
            'target_reached': False, 'error': str(error),
            'tcp_position_error': (position-pose[:3]).tolist(),
            'tcp_rotation_error_radians': float((orientation
                * Rotation.from_quat(pose[[4,5,6,3]]).inv()).magnitude())}
        if recovery is None:
            return ToolResult(False, error.reason, session.observe(), details=details)
        # The recovery moved the arm: the result reports its steps and reward.
        result = session.result(began, reward)
        result.ok, result.reason = False, error.reason
        result.details.update(details, start_recovery=recovery)
        return result
    start = np.array([state['joint_position'][name] for name in names])
    path_tcp = plan.details.pop('path_tcp_positions', None)
    path_joint_limits = plan.details.pop('path_joint_speed_limits', None)
    recovered = {'start_recovery': recovery} if recovery is not None else {}
    speed_timing = None
    if speed_m_s is not None and complete:
        retimed, speed_timing = retime_to_speed(start, path, path_tcp, float(speed_m_s),
                                                session.control_dt, path_joint_limits,
                                                limits['translation_m_s'])
        plan.details.update(speed_timing)
        common = {'requested_position': position.tolist(), 'requested_rpy_deg': angles.tolist(),
                  'frame': 'robot_base', 'target_reached': False, **recovered}
        if retimed is None:
            if speed_timing['refusal'] == 'distance_too_short':
                error = (f'speed_m_s={speed_m_s:g} needs at least {speed_timing["minimum_distance_m"]:.4f} m of travel '
                         f'(two ramps of {speed_timing["ramp_distance_m"]:.4f} m); this move is '
                         f'{speed_timing["distance_m"]:.4f} m, enough for at most '
                         f'{speed_timing["max_speed_m_s"]:.3f} m/s. No motion was executed.')
            else:
                error = (f'speed_m_s={speed_m_s:g} would exceed the TCP or joint speed limits on this move; the fastest '
                         f'allowed is about {speed_timing["max_speed_m_s"]:.3f} m/s. No motion was executed.')
            return ToolResult(False, speed_timing['refusal'], session.observe(),
                              details={**plan.details, **common, 'error': error})
        if len(retimed) > remaining:
            return ToolResult(False, 'duration_insufficient', session.observe(), details={**plan.details, **common,
                'error': 'The episode has fewer control steps left than this move needs. No motion was executed.'})
        lead = servo_lead_seconds(session, names)
        if lead is not None:
            # the simulated position servos lag a moving command by (kv+d)/kp x velocity: lead the command by that
            retimed = velocity_feedforward(start, retimed, session.control_dt, lead)
            plan.details['servo_velocity_feedforward_s'] = lead.tolist()
        path = retimed
    executed = 0
    measured_tcp = [np.asarray(robot.state()['tcp_pose'][:3], float)] if speed_timing is not None else None
    for point in path:
        if not session.can_step():
            break
        targets = {**interface.targets, **dict(zip(names,point.tolist()))}
        reward += session.step(interface.action(targets))
        interface.targets = targets
        executed += 1
        if measured_tcp is not None:
            measured_tcp.append(np.asarray(robot.state()['tcp_pose'][:3], float))

    def measured_errors():
        state = robot.state()
        pose = np.asarray(state['tcp_pose'])
        error = position-pose[:3]
        rotation_error = float((orientation*Rotation.from_quat(pose[[4,5,6,3]]).inv()).magnitude())
        reached = np.linalg.norm(error)<=interface.position_tolerance and rotation_error<=interface.rotation_tolerance
        velocity = state['joint_velocity']
        stationary = all(abs(velocity.get(name,float('inf')))<.02 for name in names)
        return error,rotation_error,bool(reached),stationary

    # Hold the final command for at most two seconds; return early once measured
    # pose and joint velocities stay settled for 0.1s. Persistent gripper mode stays intact.
    stable, settling, stalled, errors = 0, 0, False, []
    required_stable = max(1,math.ceil(.1/session.control_dt))
    economy = session.config.control_economy
    if complete and executed==len(path):
        for _ in range(max(1,math.ceil(2.0/session.control_dt))):
            if not session.can_step():
                break
            reward += session.step(interface.action(interface.targets))
            settling += 1
            error_now,_,reached,stationary = measured_errors()
            stable = stable+1 if reached and stationary else 0
            if stable>=required_stable:
                break
            if economy is not None:
                errors.append(float(np.linalg.norm(error_now)))
                window = economy['settle_stall_steps']
                if not reached and len(errors)>window and abs(errors[-1]-errors[-1-window])<economy['settle_stall_m']:
                    stalled = True
                    break
    error, rotation_error, reached, stationary = measured_errors()
    reached = reached and complete and executed==len(path)
    result = session.result(began,reward)
    result.details.update(plan.details)
    result.details.update(requested_position=position.tolist(),requested_rpy_deg=angles.tolist(),
        frame='robot_base',path_steps=len(path),
        executed_path_steps=executed,settling_steps=settling,
        tcp_position_error=error.tolist(),tcp_rotation_error_radians=rotation_error,
        target_reached=bool(reached and stationary and stable>=required_stable),
        scene_collision_checked=False,**recovered,
        **({'settling_ended_stalled': True} if stalled else {}))
    if measured_tcp is not None and len(measured_tcp) > 2:
        # the measured TCP speed while the command is at speed_m_s (one control step per sample)
        speeds = np.linalg.norm(np.diff(np.asarray(measured_tcp), axis=0), axis=1)/session.control_dt
        first, last = speed_timing['cruise_steps']
        cruise = speeds[first+1:last+1]   # with the velocity feedforward the arm follows about one control step behind
        result.details.update(measured_cruise_speed_m_s=float(np.median(cruise)) if len(cruise) else None)
    result.ok = result.ok and result.details['target_reached']
    if result.reason=='completed':
        result.reason='completed' if result.details['target_reached'] else 'target_not_settled' if reached else 'target_not_reached'
    return result
