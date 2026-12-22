from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .engine import ComponentHandle, EntityHandle, MujocoEngine
from .specs import TaskDefinition


@dataclass(frozen=True)
class ResolvedRole:
    name: str
    entity: EntityHandle


@dataclass(frozen=True)
class ResolvedRobot:
    entity: EntityHandle
    asset_id: str
    arm_joints: tuple[ComponentHandle, ...]
    gripper_contacts: tuple[EntityHandle, ...]
    end_effector: ComponentHandle


@dataclass(frozen=True)
class ResolvedScene:
    robot: ResolvedRobot


@dataclass
class TaskContext:
    engine: MujocoEngine
    scene: ResolvedScene
    roles: Mapping[str, ResolvedRole]
    instruction_values: Mapping[str, str]
    # Seconds of simulated time per control step (physics timestep x physics steps per action).
    control_dt: float
    step_count: int = 0


@dataclass(frozen=True)
class TaskInstance:
    """``logic`` has reset(context), update(context) (advance task state after physics), reward, success and
    terminated."""

    definition: TaskDefinition
    scene: ResolvedScene
    roles: Mapping[str, ResolvedRole]
    logic: Any
    instruction_values: Mapping[str, str]

    def instruction(self) -> str:
        return self.definition.instruction.format_map(self.instruction_values)
