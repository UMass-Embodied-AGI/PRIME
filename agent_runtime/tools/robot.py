"""The host side of the robot functions model code calls inside python_exec.

The worker writes each call as a request file; RobotActions executes it in the simulator (between the worker's
requests, while python_exec runs) and answers with a compact result and the new snapshot's observation ID.
"""
from dataclasses import replace
import inspect
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from ..model_state import target_rpy_deg
from ..motion.curobo import MAX_REACHABILITY_POSES, TcpPlanningError, get_tcp_planner
from ..protocol import jsonable, tool_infra_failure
from .move_tcp import move_tcp, tcp_speed_limits


def _quaternion_to_rpy(quaternion, where=""):
    try:
        q = np.asarray(quaternion, float)
    except (TypeError, ValueError):
        q = None
    if q is None or q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) == 0:
        raise ValueError(f"{where}quaternion_wxyz must contain four finite values, not all zero")
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_euler("xyz", degrees=True).tolist()


def robot_executors(session):
    interface, robot, config = session.interface, session.robot, session.config
    dt = session.control_dt
    motion_steps = config.max_tool_control_steps
    gripper_steps = min(motion_steps, max(1, math.ceil(2.0 / dt)))  # grippers run two seconds
    economy = config.control_economy

    def gripper_stall():
        widths = []

        def stop():
            widths.append(float(robot.state()['joint_position']['gripper_width']))
            window = economy['gripper_stall_steps']
            return (len(widths) >= max(economy['gripper_min_steps'], window + 1)
                    and abs(widths[-1] - widths[-1 - window]) < economy['gripper_stall_m'])
        return stop

    def move(position, rpy_deg=None, quaternion_wxyz=None, speed_m_s=None):
        if speed_m_s is not None and not config.code.move_tcp_speed:
            raise ValueError("move_tcp takes no speed_m_s argument")
        if quaternion_wxyz is not None:
            if rpy_deg is not None:
                raise ValueError("give rpy_deg or quaternion_wxyz, not both")
            rpy_deg = _quaternion_to_rpy(quaternion_wxyz)
        result = move_tcp(session, position, rpy_deg, speed_m_s=speed_m_s)
        if config.code.move_tcp_speed and "motion_seconds" not in result.details and "path_steps" in result.details:
            # the planner's own timing: one control step per point of its path
            result.details["motion_seconds"] = result.details["path_steps"] * dt
        return result

    def close_gripper():
        return interface.close_gripper(gripper_steps, stop=gripper_stall() if economy is not None else None)

    def release_gripper():
        open_width = robot.limits['gripper_width'][1]
        if economy is None:
            result = interface.move({'gripper_width': open_width}, gripper_steps)
        else:
            # Command the full opening from the first step: move() would ramp the target from the closed command,
            # and an early stop would leave it short of the opening (the RoboLab gripper is binary).
            interface.validate_targets({'gripper_width': open_width})
            interface.gripper_force_close = False
            interface.targets['gripper_width'] = open_width
            result = interface.move({}, gripper_steps, stop=gripper_stall())
        result.details['target_gripper_width_m'] = open_width
        return result

    def set_gripper(width):
        result = interface.move({'gripper_width': width}, gripper_steps)
        result.details['target_gripper_width_m'] = width
        return result

    maximum = motion_steps * dt

    def wait(seconds=min(1.0, maximum)):
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 < seconds <= maximum:
            raise ValueError(f"seconds must be in (0,{maximum}]")
        began = session.control_steps
        result = interface.move({}, min(motion_steps, math.ceil(seconds / dt)))
        result.details.update(parameters={'seconds': seconds},
                              waited_seconds=(session.control_steps - began) * dt)
        return result

    executors = {"move_tcp": move, "close_gripper": close_gripper, "release_gripper": release_gripper,
                 "set_gripper": set_gripper, "wait": wait}
    if getattr(robot, "arms", None):
        executors.update(arm_executors(session, executors))
    return executors


def arm_executors(session, executors):
    """A multi-arm robot's arm-taking actions: each makes ``arm`` the adapter's active arm (its commanded targets swap
    in, the other arm holds its own) for the action and switches back to the default arm after it."""
    robot, executors = session.robot, dict(executors)  # the single-arm executors, before the caller replaces them

    def on_arm(arm, run):
        side = robot.resolve_arm(arm)
        robot.use_arm(side, session.interface)
        try:
            result = run()
        finally:
            robot.use_arm(robot.default_arm, session.interface)
        result.details["arm"] = side
        return result

    def move_tcp(position, rpy_deg=None, quaternion_wxyz=None, arm=None, speed_m_s=None):
        return on_arm(arm, lambda: executors["move_tcp"](position, rpy_deg, quaternion_wxyz, speed_m_s))

    def close_gripper(arm=None):
        return on_arm(arm, executors["close_gripper"])

    def release_gripper(arm=None):
        return on_arm(arm, executors["release_gripper"])

    def set_gripper(width, arm=None):
        return on_arm(arm, lambda: executors["set_gripper"](width=width))

    return {"move_tcp": move_tcp, "close_gripper": close_gripper, "release_gripper": release_gripper,
            "set_gripper": set_gripper}


def target_poses(poses, state):
    """check_reachable's poses as (positions Nx3, quaternions Nx4 wxyz), each read as move_tcp reads its arguments:
    a dict {"position", "rpy_deg" | "quaternion_wxyz"} or a [position, rpy_deg] pair; no orientation keeps the
    measured one in ``state``."""
    if not isinstance(poses, (list, tuple)) or not poses:
        raise ValueError("poses must be a nonempty list of poses")
    if len(poses) > MAX_REACHABILITY_POSES:
        raise ValueError(f"at most {MAX_REACHABILITY_POSES} poses per call, got {len(poses)}; split the list")
    positions, quaternions = [], []
    for index, pose in enumerate(poses):
        if isinstance(pose, dict):
            unknown = set(pose) - {"position", "rpy_deg", "quaternion_wxyz"}
            if unknown or "position" not in pose:
                raise ValueError(f"poses[{index}]: a dict with position and optionally rpy_deg or quaternion_wxyz, "
                                 f"got keys {sorted(pose)}")
            position, rpy, quaternion = pose["position"], pose.get("rpy_deg"), pose.get("quaternion_wxyz")
        elif isinstance(pose, (list, tuple)) and len(pose) == 2:
            (position, rpy), quaternion = pose, None
        else:
            raise ValueError(f"poses[{index}]: give {{'position': [x,y,z], 'rpy_deg': [r,p,y]}} or [position, rpy_deg]")
        if quaternion is not None:
            if rpy is not None:
                raise ValueError(f"poses[{index}]: give rpy_deg or quaternion_wxyz, not both")
            rpy = _quaternion_to_rpy(quaternion, f"poses[{index}]: ")
        angles = target_rpy_deg(state, rpy)
        try:
            position, angles = np.asarray(position, float), np.asarray(angles, float)
        except (TypeError, ValueError):
            position = angles = None
        if position is None or position.shape != (3,) or angles.shape != (3,) or not np.isfinite(position).all() \
                or not np.isfinite(angles).all():
            raise ValueError(f"poses[{index}]: position and rpy_deg must each contain three finite values")
        positions.append(position)
        quaternions.append(Rotation.from_euler("xyz", angles, degrees=True).as_quat()[[3, 0, 1, 2]])
    return np.array(positions), np.array(quaternions)


def check_reachable(session, poses):
    """Whether move_tcp's planner would find a move to each pose from the current state; nothing moves. A start
    move_tcp would refuse makes every pose unreachable."""
    state = session.robot.state()
    positions, quaternions = target_poses(poses, state)
    try:
        results = get_tcp_planner(session).reachable(positions, quaternions, state=state,
                                                     limits=tcp_speed_limits(session.interface))
    except TcpPlanningError:
        return [{"reachable": False} for _ in positions]
    return [{"reachable": bool(result["reachable"])} for result in results]


def reachability_query(session):
    """check_reachable's host side. A multi-arm robot checks the arm move_tcp(arm=...) would move, inside
    robot.checking_arm (which restores every arm's command afterwards), and each result names that arm."""
    robot = session.robot
    if not getattr(robot, "arms", None):
        return lambda poses: check_reachable(session, poses)

    def on_arm(poses, arm=None):
        side = robot.resolve_arm(arm)
        with robot.checking_arm(side, session.interface):
            results = check_reachable(session, poses)
        return [{"arm": side, **result} for result in results]
    return on_arm


def action_record(action, arguments, result):
    """The compact result model code receives for one robot action; the full result goes to the event log."""
    arm = result.details.get("arm")
    if arm is not None and result.observation.data.get("robots"):
        data = result.observation.data
        result = replace(result, observation=replace(result.observation, data={**data, "robot": data["robots"][arm]}))
    if action == "move_tcp":
        details = result.details
        record = {"ok": result.ok, "reason": result.reason, "target_reached": bool(details.get("target_reached"))}
        if not record["target_reached"]:
            for key in ("tcp_position_error", "tcp_rotation_error_radians", "error"):
                if key in details:
                    record[key] = details[key]
        for key in ("motion_seconds", "measured_cruise_speed_m_s", "max_speed_m_s",
                    "minimum_distance_m", "cruise_start_m", "cruise_end_m"):
            if key in details:
                record[key] = details[key]
        recovery = details.get("start_recovery")
        if recovery and "executed_path_steps" in recovery:
            # the start was outside the joint limits and move_tcp moved those joints back inside before planning
            measured = ", ".join(f"{name} {value:.3f}" for name, value in recovery["measured_after_rad"].items())
            record["start_recovery"] = (f"before planning, moved joints back inside their limits: "
                                        f"{recovery['summary']}; measured after: {measured} rad"
                                        + ("" if recovery["complete"] else " (not completed)"))
    else:
        payload = result.to_model_dict(action, arguments)
        record = {"ok": payload["ok"], "reason": payload["reason"], **payload["details"]}
        record.pop("parameters", None)
    if arm is not None:
        record = {"arm": arm, **record}
    return jsonable({"action": action, **record})


class RobotActions:
    def __init__(self, session):
        self.session = session
        self.executors = robot_executors(session)
        # host queries act on nothing: no control step, no new snapshot, not listed under the call's actions
        self.queries = {"check_reachable": reachability_query(session)} if session.config.code.reachability_api else {}
        self.records = []  # this python_exec call's action records

    def serve(self, folder):
        """Answer pending requests in folder/rpc; returns the seconds spent executing them."""
        rpc = Path(folder) / "rpc"
        if not rpc.is_dir():
            return 0.0
        spent = 0.0
        for request in sorted(rpc.glob("*.req")):
            began = time.monotonic()
            response = self.handle(json.loads(request.read_text()))
            temporary = request.with_suffix(".resp_tmp")
            temporary.write_text(json.dumps(response))
            temporary.replace(request.with_suffix(".resp"))
            request.unlink()
            spent += time.monotonic() - began
        return spent

    def handle(self, request):
        session = self.session
        action, arguments = request.get("action"), request.get("arguments") or {}
        if session.status != "running":
            return {"episode_ended": session.reason}
        function = self.queries.get(action) or self.executors.get(action)
        if function is None:
            return {"rejected": f"Unknown robot action {action!r}"}
        try:
            inspect.signature(function).bind(**arguments)
        except TypeError as error:
            return {"rejected": f"{action}: {error}"}
        try:
            result = function(**arguments)
        except ValueError as error:
            return {"rejected": f"{action}: {error}"}
        except Exception as error:
            # Infrastructure failures are re-raised, out of python_exec, for the runner to end the episode; anything
            # else is the model's (e.g. a dict where move_tcp takes a position) and is raised in the model code.
            session.logger.record("code_robot_action_error", {"action": action, "arguments": arguments,
                                                              "type": type(error).__name__, "error": str(error)})
            if tool_infra_failure(error) is not None:
                raise
            return {"rejected": f"{action}: {type(error).__name__}: {error}"}
        if action in self.queries:
            return {"result": jsonable(result)}
        record = action_record(action, arguments, result)
        self.records.append(record)
        response = {"result": record, "observation_id": result.observation.data.get("observation_id")}
        if session.status != "running":
            response["episode_ended"] = session.reason
        return response
