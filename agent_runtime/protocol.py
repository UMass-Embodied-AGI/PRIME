from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Mapping

from .feedback import model_feedback
from .model_state import minimal_robot_state


def jsonable(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return jsonable(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Protocol numbers must be finite")
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def dumps(value: Any) -> str:
    return json.dumps(jsonable(value), ensure_ascii=False, allow_nan=False)


# Model-facing text shows floats with at most three decimals (the system prompt says so). Logs, IPC and commands keep
# full precision: use these only for what the model reads.
_DISPLAY_NUMBER = re.compile(
    r"(?<![\w./])[-+]?(?:\d+\.\d+(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)(?![\w./])"
)


def display_text(text: str) -> str:
    """Shorten standalone floating-point literals in ``text``, leaving IDs, paths and data URLs intact."""
    if text.startswith(('data:', 'http://', 'https://')):
        return text

    def replace(match):
        number = float(match.group())
        if not math.isfinite(number):
            return match.group()
        value = f'{number:.3f}'.rstrip('0').rstrip('.')
        return '0' if value in ('-0', '+0') else value
    return _DISPLAY_NUMBER.sub(replace, text)


def display_value(value: Any) -> Any:
    value = jsonable(value)
    if isinstance(value, dict):
        return {key: display_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [display_value(item) for item in value]
    if isinstance(value, float):
        rounded = round(value, 3)
        return 0.0 if rounded == 0 else rounded
    if isinstance(value, str):
        return display_text(value)
    return value


def display_dumps(value: Any) -> str:
    return json.dumps(display_value(value), ensure_ascii=False, allow_nan=False)


@dataclass
class Observation:
    data: dict[str, Any]
    images: dict[str, str] = field(default_factory=dict)  # camera -> PNG data URL
    control_step: int = 0
    sim_time_seconds: float = 0.0
    episode_status: str = "running"

    def to_dict(self) -> dict[str, Any]:
        value = jsonable(vars(self))
        robot = value.get("data", {}).get("robot", {})
        if "tcp_rpy_deg" in robot:
            robot["tcp_pose"] = [*robot["tcp_pose"][:3], *robot["tcp_rpy_deg"]]
            robot["tcp_pose_format"] = "xyz_rpy_deg"
        return value

    def text(self) -> dict[str, Any]:
        """The robot state the model reads each turn: TCP pose and gripper opening (of every arm, if several)."""
        data = self.to_dict().get("data", {})
        text = {"robot": minimal_robot_state(data.get("robot", {}))}
        if data.get("robots"):
            text["robots"] = {side: minimal_robot_state(state) for side, state in data["robots"].items()}
        return {"data": text}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    @classmethod
    def from_api(cls, call: Mapping[str, Any]) -> ToolCall:
        function = call["function"]
        arguments = function["arguments"]
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")
        if not isinstance(call.get("id"), str) or not call["id"]:
            raise ValueError("Tool call requires a nonempty id")
        if not isinstance(function.get("name"), str) or not function["name"]:
            raise ValueError("Tool call requires a name")
        jsonable(arguments)
        return cls(call["id"], function["name"], arguments)


class InfrastructureFailure(RuntimeError):
    """Raised by service or transport code for a failure that is never the model's fault. The episode ends as an
    error with ``infra_error`` in its summary and is rerun rather than scored."""


class ToolInfraError(RuntimeError):
    def __init__(self, infra_error):
        super().__init__(f"tool call failed ({infra_error['kind']}): {infra_error['error']}")
        self.infra_error = infra_error


_GPU_FAILURE = re.compile(r"\bCUDA\b|CUBLAS_STATUS|CUDNN_STATUS|cudaError|\bcuda(?:Malloc|Memcpy)")
_GPU_FAILURE_TYPES = ("OutOfMemoryError", "AcceleratorError", "CudaError")  # torch's, matched by name


def _gpu_error(error):
    return type(error).__name__ in _GPU_FAILURE_TYPES or (isinstance(error, RuntimeError)
                                                         and _GPU_FAILURE.search(str(error)) is not None)


def _causes(error):
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        yield error
        error = error.__cause__ or error.__context__


def tool_infra_failure(error):
    """The kind of infrastructure failure a tool exception is, or None when it is taken to be the model's fault (bad
    argument types and the like), which is reported to the model while the episode goes on."""
    for e in _causes(error):
        if isinstance(e, InfrastructureFailure):
            return "service"
        if _gpu_error(e):
            return "gpu"
        if isinstance(e, (ConnectionError, EOFError)):
            return "connection"
        if isinstance(e, OSError):
            return "os_error"
    return None


# Execution counters stay in the logs; the model sees outcomes, not step counts or rewards.
_HIDDEN_KEYS = {'reward', 'reward_total', 'path_steps', 'executed_path_steps', 'settling_steps'}


def _without_execution_counters(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_execution_counters(item) for key, item in value.items()
                if key not in _HIDDEN_KEYS and 'control_step' not in key}
    if isinstance(value, list):
        return [_without_execution_counters(item) for item in value]
    return value


@dataclass
class ToolResult:
    ok: bool
    reason: str
    observation: Observation
    control_steps_executed: int = 0
    reward: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return jsonable({**vars(self), "observation": self.observation.to_dict()})

    def to_model_dict(self, tool_name: str, arguments: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The compact result the model reads; the full result stays in the event log."""
        payload = _without_execution_counters(self.to_dict())
        observation = payload.pop('observation')
        return model_feedback(payload, tool_name, jsonable(arguments or {}), observation)
