from __future__ import annotations

import math

import numpy as np


class RobotInterface:
    """Holds the commanded joint targets (arm joints and gripper_width), which persist between actions.

    The gripper is either position-controlled (gripper_width target) or in force-close mode, where it keeps squeezing
    with bounded force until a width is commanded again.
    """

    # move_tcp's speed limits and arrival tolerances.
    max_translation_speed = 0.50  # m/s
    max_rotation_speed = math.pi  # rad/s
    max_joint_speed = math.pi  # rad/s
    position_tolerance = 0.002  # m
    rotation_tolerance = 0.03  # rad

    def __init__(self, session):
        self.session = session
        self.targets = dict(session.robot.state()["joint_position"])
        self.gripper_force_close = False

    def action(self, targets):
        action = self.session.robot.action(targets)
        if self.gripper_force_close:
            return {'targets': action, 'gripper_mode': 'force_close'}
        return action

    def validate_targets(self, targets):
        robot = self.session.robot
        if not isinstance(targets, dict):
            raise ValueError("targets must map public joint names to numbers")
        unknown = set(targets) - set(robot.joint_names)
        if unknown:
            raise ValueError(f"Unknown joints: {sorted(unknown)}")
        validated = {}
        for name, value in targets.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} target must be a finite number")
            low, high = robot.limits[name]
            if not low <= value <= high:
                raise ValueError(f"{name} must be in [{low}, {high}]")
            validated[name] = float(value)
        return validated

    def move(self, targets, control_steps, stop=None, hold=None):
        """Interpolate the commanded targets linearly to ``targets`` over ``control_steps``. ``stop``: checked after
        every step; True ends the move there, holding the command reached so far. ``hold``: optional callable
        returning {joint: value} that replaces those joints' interpolated commands at every step."""
        updates = self.validate_targets(targets)
        self.session.validate_tool_steps(control_steps)
        if 'gripper_width' in updates:
            self.gripper_force_close = False
        start = dict(self.targets)
        goal = {**start, **updates}
        began = self.session.control_steps
        reward = 0.0
        for index in range(1, control_steps + 1):
            if not self.session.can_step():
                break
            fraction = index / control_steps
            current = {n: start[n] + fraction * (goal[n] - start[n]) for n in start}
            if hold is not None:
                current.update(hold())
            reward += self.session.step(self.action(current))
            self.targets = current
            if stop is not None and stop():
                break
        return self.session.result(began, reward)

    def close_gripper(self, control_steps, stop=None):
        self.session.validate_tool_steps(control_steps)
        lead = self.session.config.close_gripper_hold_tip_lead_m
        if lead is not None:
            # an arm left commanding an unreached goal (a move_tcp that ended target_not_reached) stops pushing
            measured = self.session.robot.state()['joint_position']
            self.targets.update({n: float(measured[n]) for n in self.targets if n != 'gripper_width'})
        # A close_gripper while the closed command is already held (a re-close) gets no hold: the pads are not
        # starting from open, and lifting the arm would only drag a held object up.
        reclose = self.gripper_force_close
        self.gripper_force_close = True
        self.targets['gripper_width'] = 0.0
        hold = self._hold_tip(lead) if lead is not None and not reclose else None
        result = self.move({}, control_steps, stop=stop, hold=hold)
        result.details['gripper_control_mode'] = 'force_close'
        if hold is not None:
            result.details['close_arm_backoff_m'] = round(hold.backoff, 4)
        result.details['closed_gripper_width_m'] = self.session.robot.limits['gripper_width'][0]
        return result

    def _hold_tip(self, lead):
        """move()'s hold for close_gripper_hold_tip_lead_m: the arm joints that put the TCP at its measured start pose
        backed off along TCP -z by the pads' measured travel since the start of the close plus ``lead``. The lead lets
        a pad resting on a surface start moving; the backoff then follows the pads."""
        robot = self.session.robot
        state = robot.state()
        start = np.asarray(state['tcp_pose'], float)
        axis = np.asarray(state['tcp_axes_base']['z'], float)
        arm = [n for n in self.targets if n != 'gripper_width']
        travel_start = robot.close_tip_travel_m()  # travel made before this close is not backed off again

        def hold():
            hold.backoff = max(0.0, robot.close_tip_travel_m() - travel_start) + lead
            seed = {n: self.targets[n] for n in arm}
            try:
                joints = robot.solve_ik((start[:3] - hold.backoff * axis).tolist(), start[3:].tolist(),
                                        seed_joint_positions=seed)
            except ValueError:
                return seed
            return {n: float(joints[n]) for n in arm}
        hold.backoff = 0.0
        return hold
