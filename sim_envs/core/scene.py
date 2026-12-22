from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

from .specs import AssetManifest, ResolvedTask

PHYSICS_OPTIONS = {
    # The Panda's physics parameters assume this integrator (its MJCF declares it too).
    "integrator": "implicitfast",
    "solver": "Newton",
    "cone": "elliptic",
    "impratio": "10",
    "noslip_iterations": "2",
    "tolerance": "1e-10",
}
SECTIONS = ("extension", "option", "visual", "default", "asset", "worldbody", "contact", "equality", "tendon",
            "actuator", "sensor")
RESOURCE_TAGS = {"texture", "material", "mesh"}


def _load_mjcf(path: Path, prefix: str = "") -> ET.Element:
    """An asset MJCF with absolute file paths and, given ``prefix``, its resources and default classes renamed
    ``<prefix>__<name>`` (they share one namespace in the composed scene)."""
    root = ET.parse(path).getroot()
    compiler = root.find("compiler")
    mesh_directory = compiler.get("meshdir", "") if compiler is not None else ""
    renamed: dict[str, dict[str, str]] = {tag: {} for tag in RESOURCE_TAGS}
    for element in root.iter():
        filename = element.get("file")
        if filename:
            directory = mesh_directory if element.tag == "mesh" else ""
            element.set("file", str((path.parent / directory / filename).resolve()))
        if prefix and element.tag in RESOURCE_TAGS and element.get("name"):
            name = element.get("name")
            renamed[element.tag][name] = f"{prefix}__{name}"
            element.set("name", f"{prefix}__{name}")

    if prefix:
        classes = {element.get("class") for element in root.iter("default") if element.get("class")}
        for element in root.iter():
            for attribute in ("class", "childclass"):
                if element.get(attribute) in classes:
                    element.set(attribute, f"{prefix}__{element.get(attribute)}")
    for element in root.iter():
        for attribute in RESOURCE_TAGS:
            replacement = renamed[attribute].get(element.get(attribute) or "")
            if replacement:
                element.set(attribute, replacement)
    return root


def _append_children(source: ET.Element | None, target: ET.Element) -> None:
    if source is not None:
        for child in source:
            target.append(deepcopy(child))


def _pose_attributes(pose) -> dict[str, str]:
    return {"pos": " ".join(str(value) for value in pose[:3]), "quat": " ".join(str(value) for value in pose[3:])}


def _merge(source: ET.Element, sections: dict[str, ET.Element], body_name: str | None = None, body_pose=None) -> None:
    option = source.find("option")
    if option is not None:
        sections["option"].attrib.update(option.attrib)
    visual = source.find("visual")
    if visual is not None:
        sections["visual"].attrib.update(visual.attrib)
        _append_children(visual, sections["visual"])
    for tag in ("extension", "default", "asset", "contact", "equality", "tendon", "actuator", "sensor"):
        _append_children(source.find(tag), sections[tag])
    worldbody = source.find("worldbody")
    for child in worldbody if worldbody is not None else ():
        copied = deepcopy(child)
        if body_name and copied.tag == "body" and copied.get("name") == body_name:
            copied.attrib.update(_pose_attributes(body_pose))
        sections["worldbody"].append(copied)


def _role_body(name: str, asset: AssetManifest, pose, base_motion: str, sections: dict[str, ET.Element]) -> ET.Element:
    """The role's body, named after the role and placed at ``pose``: the asset's body "object" (else its first body),
    every name inside prefixed ``<role>__``."""
    if base_motion not in {"free", "fixed"}:
        raise ValueError(f"unsupported role base_motion {base_motion!r}")
    body = ET.Element("body", {"name": name, **_pose_attributes(pose)})
    if base_motion == "free":
        ET.SubElement(body, "freejoint", {"name": f"{name}__freejoint"})
    source = _load_mjcf(asset.model_path, name)
    for tag in ("extension", "contact", "equality"):
        if source.find(tag) is not None:
            raise ValueError(f"role asset {asset.id!r}: <{tag}> is not supported")
    _append_children(source.find("asset"), sections["asset"])
    _append_children(source.find("default"), sections["default"])
    bodies = list(source.find("worldbody").iter("body"))
    body.append(deepcopy(next((b for b in bodies if b.get("name") == "object"), bodies[0])))
    for element in body.iter():
        element_name = element.get("name")
        if element is not body and element_name and not element_name.startswith(f"{name}__"):
            element.set("name", f"{name}__{element_name}")
    return body


def build_scene_xml(task: ResolvedTask, assets: dict[str, AssetManifest], role_poses: dict[str, tuple]) -> str:
    """The scene MJCF text. The robot's "home" keyframe becomes the scene's, extended by the free roles' poses."""
    environment = task.environment
    robot_source = _load_mjcf(assets[environment.robot].model_path)
    table = assets[environment.table]

    root = ET.Element("mujoco", {"model": f"prime_{task.definition.id}"})
    ET.SubElement(root, "compiler", {"angle": "radian", "autolimits": "true"})
    sections = {tag: ET.SubElement(root, tag) for tag in SECTIONS}
    sections["option"].attrib.update(PHYSICS_OPTIONS)
    _merge(robot_source, sections)
    _merge(_load_mjcf(table.model_path, table.id), sections, table.table_root_body, environment.table_surface_pose)
    _merge(_load_mjcf(assets[environment.background].model_path, environment.background), sections)

    qpos = next(key for key in robot_source.find("keyframe").findall("key") if key.get("name") == "home")
    home = {"name": "home", "qpos": qpos.get("qpos", "").split()}
    if qpos.get("ctrl"):
        home["ctrl"] = qpos.get("ctrl")
    for name, role in task.definition.roles.items():
        pose = role_poses[name]
        sections["worldbody"].append(_role_body(name, assets[role.asset], pose, role.base_motion, sections))
        if role.base_motion == "free":
            home["qpos"].extend(str(value) for value in pose)
    home["qpos"] = " ".join(home["qpos"])
    ET.SubElement(ET.SubElement(root, "keyframe"), "key", home)

    for tag in SECTIONS:
        if not sections[tag].attrib and len(sections[tag]) == 0:
            root.remove(sections[tag])
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")
