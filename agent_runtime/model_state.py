"""Shared model-facing robot conventions, independent of a robot backend."""


def minimal_robot_state(robot):
    pose = robot.get('tcp_pose')
    tcp = None
    if pose is not None:
        if isinstance(pose, dict):
            tcp = {'position': list(pose['position']), 'rpy_deg': list(pose['rpy_deg'])}
        else:
            if robot.get('tcp_rpy_deg') is not None:
                angles = list(robot['tcp_rpy_deg'])
            elif len(pose) == 7:
                from scipy.spatial.transform import Rotation
                angles = Rotation.from_quat([pose[4], pose[5], pose[6], pose[3]]).as_euler(
                    'xyz', degrees=True).tolist()
            elif len(pose) == 6 and robot.get('tcp_pose_format') == 'xyz_rpy_deg':
                angles = list(pose[3:])
            else:
                raise ValueError('TCP pose must be xyz+wxyz or explicitly labelled xyz_rpy_deg')
            tcp = {'position': list(pose[:3]), 'rpy_deg': angles}
    width = robot.get('gripper_width', robot.get('joint_position', {}).get('gripper_width'))
    return {'tcp_pose': tcp, 'gripper_width': width}


def target_rpy_deg(robot, requested):
    """Resolve an omitted target orientation from measured state, never zero-fill."""
    if requested is not None:
        return requested
    pose = minimal_robot_state(robot)['tcp_pose']
    if pose is None:
        raise ValueError('Current TCP orientation is unavailable; provide rpy_deg explicitly')
    return pose['rpy_deg']
