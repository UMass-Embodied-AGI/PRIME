from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .engine import MujocoEngine
from .task import TaskContext, TaskInstance


@dataclass(frozen=True)
class StepResult:
    observation: Mapping[str, Any]
    reward: float
    success: bool
    terminated: bool


class SimEnv:
    def __init__(self, engine: MujocoEngine, controller, task: TaskInstance, physics_steps_per_action: int) -> None:
        if physics_steps_per_action < 1:
            raise ValueError("physics_steps_per_action must be at least 1")
        self.engine = engine
        self.controller = controller
        self.task = task
        self.physics_steps_per_action = int(physics_steps_per_action)
        self.context = TaskContext(
            engine=engine,
            scene=task.scene,
            roles=task.roles,
            instruction_values=task.instruction_values,
            control_dt=float(engine.model.opt.timestep) * self.physics_steps_per_action,
        )

    def reset(self) -> Mapping[str, Any]:
        self.engine.reset()
        self.context.step_count = 0
        self.controller.reset(self.context)
        self.task.logic.reset(self.context)
        self.task.logic.update(self.context)
        return {}

    def step(self, action: Any) -> StepResult:
        self.engine.apply_control(self.controller.command(action, self.context))
        self.engine.step(self.physics_steps_per_action)
        self.context.step_count += 1
        self.task.logic.update(self.context)
        return StepResult(
            observation={},
            reward=float(self.task.logic.reward(self.context)),
            success=bool(self.task.logic.success(self.context)),
            terminated=bool(self.task.logic.terminated(self.context)),
        )

    def close(self) -> None:
        self.engine.close()

    def render(self, camera: str) -> Any:
        return self.engine.render(camera)
