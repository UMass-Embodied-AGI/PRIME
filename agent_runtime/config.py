from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass
class ModelConfig:
    """An OpenAI-compatible chat-completions server (vLLM)."""
    name: str = "prime"  # the name the vLLM server serves the model under
    base_url: str = "http://127.0.0.1:8000/v1"
    temperature: float = 0.2
    max_tokens: int = 2048
    timeout_seconds: float = 120.0
    extra_body: dict[str, Any] = field(default_factory=dict)  # merged into every request (chat_template_kwargs, ...)
    thinking_token_budget: int | None = None

    def __post_init__(self):
        parsed = urlparse(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("model.base_url must be an HTTP(S) URL without credentials")
        if not self.name:
            raise ValueError("model.name must not be empty")
        _positive_int(self.max_tokens, "model.max_tokens")
        if self.thinking_token_budget is not None:
            _positive_int(self.thinking_token_budget, "model.thinking_token_budget")
            if self.thinking_token_budget >= self.max_tokens:
                raise ValueError("thinking_token_budget must be smaller than max_tokens to leave room for actions")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("model.timeout_seconds must be positive")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("model.temperature must be finite and nonnegative")
        reserved = {"model", "messages", "tools", "stream", "tool_choice", "parallel_tool_calls", "max_tokens",
                    "temperature", "thinking_token_budget"}
        if not isinstance(self.extra_body, dict) or reserved & set(self.extra_body):
            raise ValueError("model.extra_body must be an object that sets no field the client sets itself")


@dataclass
class CodeConfig:
    python_timeout_seconds: float = 60.0  # Python computation per call; time spent in robot actions is excluded
    stdout_limit_chars: int = 8000
    # True: get_cloud(observation_id, camera) returns one camera's points with each point's source pixel. False: no
    # depth reaches the model; snapshots keep each camera's RGB and calibration only, get_cloud() is gone and the
    # briefing says so.
    depth: bool = True
    # check_reachable(poses): whether move_tcp's planner would find a motion to each of a batch of poses, without moving.
    reachability_api: bool = False
    # move_tcp(..., speed_m_s=v): ramp up, move along the straight line at TCP speed v, ramp down (billiards strikes).
    move_tcp_speed: bool = False

    def __post_init__(self):
        _positive_int(self.stdout_limit_chars, "code.stdout_limit_chars")
        timeout = self.python_timeout_seconds
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("code.python_timeout_seconds must be positive")
        for name in ("depth", "reachability_api", "move_tcp_speed"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"code.{name} must be a boolean")


ECONOMY_STEP_KEYS = ('settle_stall_steps', 'gripper_min_steps', 'gripper_stall_steps', 'path_min_steps')
ECONOMY_THRESHOLD_KEYS = ('settle_stall_m', 'gripper_stall_m', 'path_speed_fraction')


@dataclass
class ExperimentConfig:
    task: str
    robot: str
    embodiment: str
    # sim_envs only (the billiards tasks): a name in sim_envs/environments/.
    environment: str
    model_image_size: list[int]  # [height, width] images shown by model code are resized to
    # Once a prompt reaches this many tokens, the oldest turns are dropped to stay under it.
    history_window_tokens: int
    seed: int = 0
    observation_cameras: list[str] = field(default_factory=lambda: ["agentview"])
    image_size: list[int] = field(default_factory=lambda: [256, 256])  # [height, width] of the rendered cameras
    environment_briefing: dict[str, Any] = field(default_factory=dict)  # extra system-prompt facts (frames, ...)
    # Only the newest image_history_limit image-bearing messages keep their images.
    image_history_limit: int = 1
    # Fewer idle control steps (None: off; all keys required):
    #   settle_stall_*: move_tcp's settling ends (target_not_reached) once the TCP error stops changing;
    #   gripper_*: close_gripper and release_gripper end once the measured width stops changing, after gripper_min_steps;
    #   path_*: cuRobo paths are retimed to path_speed_fraction of the speed limits, with at least path_min_steps steps.
    control_economy: dict | None = None
    # For grippers whose pads advance along the approach axis while closing (robot.close_tip_travel_m): during
    # close_gripper the arm backs the TCP off along TCP -z by the pads' measured travel plus this lead (m). None: off.
    close_gripper_hold_tip_lead_m: float | None = None
    code: CodeConfig = field(default_factory=CodeConfig)
    vllm: dict[str, Any] = field(default_factory=dict)  # the model server's settings (scripts/deployment/serve_vllm.py)
    physics_steps_per_action: int = 20  # sim_envs only
    max_control_steps: int = 1000
    max_tool_control_steps: int = 200
    max_turns: int = 50
    max_total_tokens: int = 32000
    max_wall_time_seconds: float = 600.0
    model: ModelConfig = field(default_factory=ModelConfig)
    # {"embodiments": ["module:function", ...]}: functions called with the embodiment registry before the episode.
    plugins: dict[str, list[str]] = field(default_factory=dict)
    benchmark: dict[str, Any] | None = None  # an external benchmark's options (benchmark_envs/factory.py)

    def __post_init__(self):
        if self.benchmark is not None:
            from benchmark_envs.factory import validate_config
            validate_config(self.benchmark)
        if not isinstance(self.environment_briefing, dict):
            raise ValueError("environment_briefing must be an object")
        json.dumps(self.environment_briefing, allow_nan=False)
        for name in ("physics_steps_per_action", "max_control_steps", "max_tool_control_steps", "max_turns",
                     "max_total_tokens", "image_history_limit", "history_window_tokens"):
            _positive_int(getattr(self, name), name)
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if not math.isfinite(self.max_wall_time_seconds) or self.max_wall_time_seconds <= 0:
            raise ValueError("max_wall_time_seconds must be positive")
        for name in ("image_size", "model_image_size"):
            size = getattr(self, name)
            if len(size) != 2:
                raise ValueError(f"{name} must be [height, width]")
            for dimension in size:
                _positive_int(dimension, name)
        if (not isinstance(self.observation_cameras, list) or not self.observation_cameras
                or any(not isinstance(c, str) or not c for c in self.observation_cameras)
                or len(set(self.observation_cameras)) != len(self.observation_cameras)):
            raise ValueError("observation_cameras must be a nonempty list of unique camera names")
        economy = self.control_economy
        if economy is not None:
            keys = ECONOMY_STEP_KEYS + ECONOMY_THRESHOLD_KEYS
            if not isinstance(economy, dict) or set(economy) != set(keys):
                raise ValueError(f"control_economy must be null or an object with exactly {sorted(keys)}")
            if any(type(economy[k]) is not int or economy[k] < 1 for k in ECONOMY_STEP_KEYS):
                raise ValueError(f"control_economy {ECONOMY_STEP_KEYS} must be integers >= 1")
            if any(isinstance(economy[k], bool) or not isinstance(economy[k], (int, float)) or not economy[k] > 0
                   for k in ECONOMY_THRESHOLD_KEYS) or economy['path_speed_fraction'] > 1:
                raise ValueError("control_economy thresholds must be positive and path_speed_fraction in (0, 1]")
        lead = self.close_gripper_hold_tip_lead_m
        if lead is not None and (isinstance(lead, bool) or not isinstance(lead, (int, float)) or not 0 <= lead <= 0.01):
            raise ValueError("close_gripper_hold_tip_lead_m must be null or a number of metres in [0, 0.01]")
        if not self.task or not self.robot or not self.embodiment:
            raise ValueError("task, robot, and embodiment must be nonempty")
        if set(self.plugins) - {"embodiments"}:
            raise ValueError("plugins has only the embodiments category")
        for entries in self.plugins.values():
            if not isinstance(entries, list) or any(not isinstance(e, str) or ":" not in e for e in entries):
                raise ValueError("plugins must be lists of module:function entrypoints")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        data["model"] = ModelConfig(**data.get("model", {}))
        data["code"] = CodeConfig(**data.get("code", {}))
        return cls(**data)


def merge(base, override):
    result = dict(base)
    for key, value in override.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


def read_config(path: str | Path) -> dict:
    """A JSON config's data. ``"extends": "<file>"`` (relative to this file) starts from that file's data."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: a config must be a JSON object")
    parent = data.pop("extends", None)
    return merge(read_config(path.parent / parent), data) if parent else data


def load_config(path: str | Path) -> ExperimentConfig:
    return ExperimentConfig.from_dict(read_config(path))
