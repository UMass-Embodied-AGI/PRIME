from __future__ import annotations

from pathlib import Path

from .engine import MujocoEngine
from .env import SimEnv
from .scene import build_scene_xml
from .specs import (EnvironmentConfig, ResolvedTask, load_assets, load_entrypoint, load_environment_file,
                    load_task)
from .task import ResolvedRobot, ResolvedRole, ResolvedScene, TaskInstance

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def _task_path(task: str) -> Path:
    for path in sorted((PACKAGE_ROOT / "tasks").glob("*/definition.yaml")):
        if load_task(path).id == task:
            return path
    raise ValueError(f"unknown task {task!r}")


def load_environment(environment: str) -> EnvironmentConfig:
    path = PACKAGE_ROOT / "environments" / f"{environment}.yaml"
    if not path.is_file():
        raise ValueError(f"unknown environment {environment!r}")
    return load_environment_file(path)


def _role_poses(task: ResolvedTask) -> dict[str, tuple[float, ...]]:
    """Every role's pose [x, y, z, qw, qx, qy, qz] from the task's initial layout entrypoint."""
    layout = load_entrypoint(task.definition.initial_layout_entrypoint)(task)
    poses = {name: tuple(float(value) for value in pose) for name, pose in layout.items()}
    if poses.keys() != task.definition.roles.keys() or any(len(pose) != 7 for pose in poses.values()):
        raise ValueError(f"task layout must give every role one 7-value pose: {poses}")
    return poses


def make_env(task: str, *, environment: str, seed: int, image_size: tuple[int, int] = (256, 256),
             physics_steps_per_action: int = 20) -> SimEnv:
    """``task`` is a task id; ``environment`` a name in ``sim_envs/environments/``."""
    environment = load_environment(environment)
    definition = load_task(_task_path(task))
    assets = load_assets(PACKAGE_ROOT / "assets")
    robot = assets[environment.robot].robot
    table_root_body = assets[environment.table].table_root_body
    if robot is None:
        raise ValueError(f"asset {environment.robot!r} is not a robot")
    if table_root_body is None:
        raise ValueError(f"asset {environment.table!r} is not a table")
    values = load_entrypoint(definition.instruction_values_entrypoint)(seed)
    instruction_values = {str(name): str(value) for name, value in values.items()}
    resolved = ResolvedTask(definition, environment, instruction_values)
    xml = build_scene_xml(resolved, assets, _role_poses(resolved))

    controller = load_entrypoint(robot.controller_entrypoint)()
    engine = MujocoEngine(xml, image_size, robot.root_body)
    try:
        robot_entity = engine.entity(robot.root_body)
        scene = ResolvedScene(ResolvedRobot(
            robot_entity,
            environment.robot,
            arm_joints=tuple(engine.component(robot_entity, "joints", name) for name in robot.arm_joints),
            gripper_contacts=tuple(engine.entity(name) for name in robot.gripper_contact_bodies),
            end_effector=engine.component(robot_entity, "frames", robot.end_effector_frame),
        ))
        roles = {name: ResolvedRole(name, engine.entity(name)) for name in definition.roles}
        task_instance = TaskInstance(definition, scene, roles, load_entrypoint(definition.logic_entrypoint)(),
                                     instruction_values)
        return SimEnv(engine, controller, task_instance, physics_steps_per_action)
    except Exception:
        engine.close()
        raise
