from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True)
class RoleSpec:
    asset: str
    base_motion: str


@dataclass(frozen=True)
class RobotAssetSpec:
    controller_entrypoint: str
    root_body: str
    end_effector_frame: str
    arm_joints: tuple[str, ...]
    gripper_contact_bodies: tuple[str, ...]


@dataclass(frozen=True)
class AssetManifest:
    id: str
    model_path: Path  # the asset's MJCF file
    robot: RobotAssetSpec | None = None
    table_root_body: str | None = None


@dataclass(frozen=True)
class EnvironmentConfig:
    robot: str
    table: str
    background: str
    # World pose of the table's root body: [x, y, z, qw, qx, qy, qz].
    table_surface_pose: tuple[float, ...]


@dataclass(frozen=True)
class TaskDefinition:
    id: str
    roles: Mapping[str, RoleSpec]
    instruction: str
    logic_entrypoint: str
    initial_layout_entrypoint: str
    # seed -> the values that fill the instruction template (and that the layout and logic read)
    instruction_values_entrypoint: str


@dataclass(frozen=True)
class ResolvedTask:
    """One episode's task: what the layout entrypoint receives."""

    definition: TaskDefinition
    environment: EnvironmentConfig
    instruction_values: Mapping[str, str]


def load_entrypoint(value: str) -> Any:
    module_name, separator, attribute = value.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("entrypoint must look like 'module.path:ClassName'")
    return getattr(importlib.import_module(module_name), attribute)


def _yaml(path: Path) -> Mapping[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"expected a YAML mapping in {path}")
    return data


def load_task(path: Path) -> TaskDefinition:
    data = _yaml(path)
    return TaskDefinition(
        id=data["id"],
        roles={name: RoleSpec(role["asset"], role["base_motion"]) for name, role in data["roles"].items()},
        instruction=data["instruction"],
        logic_entrypoint=data["logic_entrypoint"],
        initial_layout_entrypoint=data["initial_layout_entrypoint"],
        instruction_values_entrypoint=data["instruction_values_entrypoint"],
    )


def load_environment_file(path: Path) -> EnvironmentConfig:
    data = _yaml(path)
    unknown = sorted(set(data) - {"robot", "table", "background", "table_surface_pose"})
    if unknown:
        raise ValueError(f"unknown keys in {path}: {unknown}")
    pose = data["table_surface_pose"]
    if len(pose) != 7:
        raise ValueError("table_surface_pose must have 7 values")
    return EnvironmentConfig(
        robot=data["robot"],
        table=data["table"],
        background=data["background"],
        table_surface_pose=tuple(float(value) for value in pose),
    )


def load_assets(root: Path) -> dict[str, AssetManifest]:
    assets = {}
    for path in sorted(root.rglob("asset.yaml")):
        data = _yaml(path)
        if data["model"]["format"] != "mjcf":
            raise ValueError(f"asset {data['id']!r} is not an MJCF model")
        robot = data.get("robot")
        asset = AssetManifest(
            id=data["id"],
            model_path=(path.parent / data["model"]["files"]["model"]).resolve(),
            robot=None if robot is None else RobotAssetSpec(
                controller_entrypoint=robot["controller"]["entrypoint"],
                root_body=robot["root_body"],
                end_effector_frame=robot["end_effector_frame"],
                arm_joints=tuple(robot["arm_joints"]),
                gripper_contact_bodies=tuple(robot["gripper_contact_bodies"]),
            ),
            table_root_body=data["table"]["root_body"] if "table" in data else None,
        )
        if asset.id in assets:
            raise ValueError(f"duplicate asset id {asset.id!r}")
        assets[asset.id] = asset
    return assets
