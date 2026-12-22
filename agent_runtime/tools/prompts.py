import math
from pathlib import Path

from .move_tcp import SPEED_RAMP_ACCEL_M_S2

PYTHON_DESCRIPTION = ("Run Python in the persistent episode namespace. Robot functions called in the code "
                      "execute in the simulator while it runs.")
FINISH_DESCRIPTION = "End the episode with an explanation."
FINISH_REASON_DESCRIPTION = "Why you are stopping. Environment evaluation determines actual task success."

GRIPPER_FEEDBACK = (
    'Gripper calls always return measured_gripper_width_m, including errors; null means '
    'unavailable. Failed calls have no action state. An action state only compares the '
    'measured opening when the call ended with its target; a not_fully_* state means it '
    'missed (still moving or blocked) and is not evidence of contact. Width feedback alone '
    'does not certify contact, pickup, support, or release.'
)

WORKFLOW = (
    'Use the latest observation and tool results; replace contradicted beliefs and mark '
    'unknowns. Claim completion only '
    'when action history and current observations support every task requirement. Placement '
    'requires evidence of release, support at the required destination, and robot separation;'
    ' proximity or an intended action is insufficient.'
    ' Act through python_exec: inspect data, compute, and call robot functions in code, checking each '
    'returned result before relying on it. Camera images arrive only between turns; call look() to end a '
    'call early when you need to see the scene.'
    ' When the task is complete, call finish.'
)

# The observation fields and get_cloud() text: with code.depth one camera's points with their source pixels, without
# no cloud at all.
_NO_DEPTH = ('No depth image or point cloud is provided: each camera gives only its RGB image, with its calibration '
             '(intrinsics and camera_to_base) in obs["cameras"].')
_CAMERA_OBSERVATION_FIELDS = ('Fields include robot, rgb (camera -> uint8 HxWx3), cameras (camera -> {"intrinsics": '
                              '3x3 float numpy array in pixels, "camera_to_base": 4x4 float numpy array}), observation_id and control_step.')
_CAMERA_CLOUD = ('get_cloud(observation_id=None, camera=None) returns the points one camera measured in a snapshot: '
                 'get_cloud() the current snapshot, get_cloud(id) a specified one, and get_cloud(camera="...") '
                 'chooses the camera, one of the obs["rgb"] keys (default "{camera}"). The dict has xyz (Nx3, '
                 'robot-base metres), rgb (Nx3 uint8), pixel_uv (Nx2 int: the column u and row v of the pixel each '
                 'point comes from in obs["rgb"][camera]), camera (the camera\'s name) and observation_id. Points are '
                 'the visible surfaces that camera measured, about 1 mm apart; pixels with no valid depth or showing '
                 'the robot have no point. To find the 3D points of something seen in an image, select its pixels in '
                 'that camera\'s image and keep the points whose pixel_uv falls on them.')

# Multi-arm embodiments only (robot.arms).
_ARMS = ('\nArms: the robot has {count} arms, {names}. move_tcp, close_gripper, release_gripper, set_gripper{reach} and '
         'get_eef_geometry take an optional arm={choices}; omitted, they act on the default arm, "{default}". One arm '
         'moves at a time: during one arm\'s action every other arm holds its commanded pose and gripper. move_tcp '
         'plans the moving arm\'s path clear of the other arms where they are (no other obstacle is avoided); a '
         'move whose path or goal would make the arms collide fails with reason arm_arm_collision, naming the moving '
         'arm\'s link, the other arm and its link, and whether at the goal or along the path, and executes nothing. '
         'Each result includes the arm that acted{checked}. obs["robots"][name] holds each arm\'s state with the '
         'same fields as robot (tcp_pose, gripper_width, joint_position, tcp_axes_base, finger fields); robot is '
         'obs["robots"]["{default}"].')

# code.reachability_api only: check_reachable(), after look() in the robot function list.
_REACHABILITY = ('\n- check_reachable(poses{arm}): whether move_tcp would find a motion to each pose from the current '
                 'robot state{arms}, for a list of at most {limit} poses given as move_tcp takes them '
                 '({{"position": [x,y,z], "rpy_deg": [roll,pitch,yaw]}} dicts, the form of robot["tcp_pose"], or '
                 '[position, rpy_deg] pairs). It runs move_tcp\'s own planner (inverse kinematics, joint limits, '
                 'self-collision and the path to the pose) and returns one {{"reachable": true}} or '
                 '{{"reachable": false}} per pose, in order. true means move_tcp called now with that pose finds a path '
                 'to it; the motion can still be stopped by contact with objects, which the planner does not model, or '
                 'by the episode running out of control steps. It does not move the robot or use control steps: use it '
                 'to choose feasible grasp and approach poses before moving. One call checks all its poses together: '
                 'pass every candidate in one list rather than calling it once per pose, which is much slower.')
_REACHABILITY_ARMS = ' (the other arms where they are, as move_tcp plans the arm)'

# code.move_tcp_speed only: move_tcp's speed_m_s argument and its profile, after move_tcp's own line.
_MOVE_TCP_SPEED = (
    ' move_tcp(..., speed_m_s=v) times the move by speed: from rest the TCP speeds up along the straight line over the '
    'first π·v²/(4a) metres (a = {accel:g} m/s², so about {k:.3f}·v² m: {example:.1f} cm at 0.4 m/s), then moves at the '
    'constant speed v, then slows down to rest over the last π·v²/(4a) metres; the orientation turns in step with the '
    'position. The arm tracks this speed profile to within about one control step, so during the constant-speed part '
    'the measured TCP speed is v to within about 2%. Without speed_m_s the planner '
    'chooses the timing. A speed above {translation_m_s:g} m/s, or one that would drive a joint past its velocity limit '
    '(Panda: joints 1-4 2.175 rad/s, joints 5-7 2.61 rad/s), is refused without moving and the result gives '
    'max_speed_m_s, the fastest allowed for that move; a move shorter than the two ramps together is refused with '
    'minimum_distance_m and max_speed_m_s. The result of a move with speed_m_s reports cruise_start_m and cruise_end_m, '
    'the distances from the start where the commanded constant speed begins and ends, and measured_cruise_speed_m_s, '
    'the measured TCP speed during it. Give speed_m_s for a move whose speed matters, such as a strike, and omit it for '
    'other moves: a long move that swings the arm or turns the wrist can be refused even at a modest speed, because '
    'some joint would have to pass its velocity limit.')


def interface_briefing(*, observation_briefing, timeout_seconds, stdout_limit, depth, camera_cloud=None, arms=None,
                       default_arm=None, reachability_limit=None, move_tcp_speed=None):
    """interface.md with the parts for the enabled options filled in."""
    text = Path(__file__).with_name('interface.md').read_text()
    speed = ''
    if move_tcp_speed is not None:
        k = math.pi / (4 * SPEED_RAMP_ACCEL_M_S2)  # ramp distance per (m/s)^2
        speed = _MOVE_TCP_SPEED.format(accel=SPEED_RAMP_ACCEL_M_S2, k=k, example=100 * k * 0.16,
                                       translation_m_s=move_tcp_speed)
    text = text.replace('{{MOVE_TCP_SPEED}}', speed)
    reachability = ''
    if reachability_limit is not None:
        reachability = _REACHABILITY.format(limit=reachability_limit, arm=', arm=None' if arms else '',
                                            arms=_REACHABILITY_ARMS if arms else '')
    text = text.replace('{{REACHABILITY}}', reachability)
    arms_text = ''
    if arms:
        arms_text = _ARMS.format(count=len(arms), names=' and '.join(f'"{a}"' for a in arms),
                                 choices='|'.join(f'"{a}"' for a in arms), default=default_arm,
                                 reach=', check_reachable' if reachability_limit is not None else '',
                                 checked=' or was checked' if reachability_limit is not None else '')
    text = text.replace('{{ARMS}}', arms_text)
    if not depth:
        fields, cloud, observation_briefing = _CAMERA_OBSERVATION_FIELDS, _NO_DEPTH, ''
        text = text.replace('read obs, robot or get_cloud() again', 'read obs or robot again')
    else:
        fields, cloud = _CAMERA_OBSERVATION_FIELDS, _CAMERA_CLOUD.replace('{camera}', camera_cloud)
    return (text.replace('{{OBSERVATION_FIELDS}}', fields).replace('{{CLOUD}}', cloud)
                .replace('{{BACKEND_OBSERVATION_BRIEFING}}', observation_briefing)
                .replace('{{TIMEOUT}}', f'{timeout_seconds:g}')
                .replace('{{STDOUT_LIMIT}}', str(stdout_limit)))
