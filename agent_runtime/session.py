from __future__ import annotations

import time

from .interface import RobotInterface
from .measurement import MeasurementModel
from .observations import observe
from .protocol import ToolResult


# The point-cloud briefing's sensor-error sentences, added when the environment simulates that error.
DEPTH_NOISE_BRIEFING = (
    " Depth and point clouds are noisy, as from a real RGB-D camera: expect per-point "
    "depth error, missing points and dropouts along object edges.")
STEREO_MIN_DEPTH_BRIEFING = (
    " Surfaces closer than {min_depth_m:.2f} m to a camera have no depth: they are missing "
    "from its point cloud, including the gripper fingers in the wrist camera.")
DEPTH_EDGE_FILTER_BRIEFING = (
    " Before the point cloud is built, depth pixels at depth discontinuities (object edges, where a stereo sensor "
    "gives points floating between an object and the background) are removed: object outlines in the cloud are "
    "slightly eroded, and thin or small parts can be missing.")


def sensor_error_briefing(measurement):
    if measurement is None:
        return ""
    text = ""
    if measurement.depth_noise is not None:
        text += DEPTH_NOISE_BRIEFING
        text += STEREO_MIN_DEPTH_BRIEFING.format(min_depth_m=measurement.depth_noise.min_depth_m)
    if measurement.depth_edge_filter is not None:
        text += DEPTH_EDGE_FILTER_BRIEFING
    return text


class Session:
    def __init__(self, env, config, robot, logger):
        self.env, self.config, self.robot, self.logger = env, config, robot, logger
        lead = config.close_gripper_hold_tip_lead_m
        if lead is not None:
            if not hasattr(robot, 'close_tip_travel_m'):
                raise ValueError("close_gripper_hold_tip_lead_m needs a robot whose pads advance while closing")
            robot.briefing = {**robot.briefing, 'gripper': robot.briefing['gripper'].replace(
                robot.close_travel_briefing,
                f'While close_gripper runs, the arm backs the TCP off along TCP -z as the pads advance, so the pad '
                f'tips close at their starting height plus about {lead * 1000:.0f} mm.')}
        self.clock = time.monotonic
        self.started = self.clock()
        self.deadline = self.started + config.max_wall_time_seconds
        self.control_steps = 0
        self.runner = None
        self.reward_total = 0.0
        self.status = "running"
        self.reason = None
        self.observation_hooks = []  # each takes and returns the Observation (python_exec: snapshot export)
        self.cleanup_hooks = []
        self.observation_briefing = (
            "The host removes robot pixels using simulator robot-only segmentation. "
            "Unknown space is not certified free.")
        self.control_dt = (float(env.control_dt) if hasattr(env, 'control_dt') else
                           float(env.engine.model.opt.timestep) * env.physics_steps_per_action)
        self.raw_observation = env.reset()
        # The environment's simulated depth error, or None.
        self.measurement = MeasurementModel.from_env(env)
        self.observation_briefing += sensor_error_briefing(self.measurement)
        self.interface = RobotInterface(self)
        logger.record("episode_start", {"instruction": env.task.instruction()})

    def finish(self, status, reason):
        """The first status and reason stick."""
        if self.status == "running":
            self.status, self.reason = status, reason

    def check_limits(self):
        if self.clock() >= self.deadline:
            self.finish("budget_exhausted", "wall_time_budget")
        if self.control_steps >= self.config.max_control_steps:
            self.finish("budget_exhausted", "control_step_budget")

    def can_step(self):
        self.check_limits()
        return self.status == "running"

    def validate_tool_steps(self, steps):
        if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
            raise ValueError("control_steps must be a positive integer")
        if steps > self.config.max_tool_control_steps:
            raise ValueError(f"control_steps exceeds tool limit {self.config.max_tool_control_steps}")

    def observe(self):
        self.check_limits()
        observation = observe(self, self.config.observation_cameras)
        for hook in self.observation_hooks:
            observation = hook(observation) or observation
        observation.data['remaining_budget'] = self.remaining_budget()
        return observation

    def remaining_budget(self):
        runner = self.runner
        return {
            'wall_time_seconds': max(0.0, self.deadline - self.clock()),
            'model_turns': max(0, self.config.max_turns - (runner.turns if runner else 0)),
            'control_steps': max(0, self.config.max_control_steps - self.control_steps),
            'total_tokens': (max(0, self.config.max_total_tokens - (runner.total_tokens if runner else 0))
                             if runner is None or runner.usage_complete else None),
            'token_usage_complete': runner.usage_complete if runner else True,
        }

    def step(self, action):
        if not self.can_step():
            raise RuntimeError("Cannot advance a terminal episode")
        result = self.env.step(action)
        self.control_steps += 1
        self.reward_total += float(result.reward)
        self.raw_observation = result.observation
        if result.success:
            self.finish("success", "task_success")
        elif result.terminated:
            self.finish("failure", "task_terminated")
        self.check_limits()
        return float(result.reward)

    def result(self, began, reward=0.0):
        observation = self.observe()
        return ToolResult(self.status in {"running", "success"},
                          "completed" if self.status == "running" else self.reason,
                          observation, self.control_steps - began, reward, {})

    def close(self):
        errors = []
        for hook in reversed(self.cleanup_hooks):
            try:
                hook()
            except Exception as error:
                errors.append(error)
        self.cleanup_hooks.clear()
        if errors:
            raise errors[0]
