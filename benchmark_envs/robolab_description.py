"""RoboLab's DROID robot (Franka Panda + Robotiq 2F-85) read from RoboLab's own USD: meshes per rigid body, joints,
and a planning URDF.

A joint's parent->child transform at q = 0 is ``T(localPos0, localRot0) @ inv(T(localPos1, localRot1))`` and its axis,
in the child frame, is ``R(localRot1) @ e_axis``. The 2F-85 is a closed linkage, which URDF cannot express, so the
planning URDF fixes the gripper bodies at measured open-gripper poses.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ARM_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
ARM_LINKS = tuple(f"panda_link{i}" for i in range(0, 9))
GRIPPER_ROOT = "base_link"  # /panda/Gripper/Robotiq_2F_85/base_link
# effort (N m) and velocity (rad/s) limits of RoboLab's DroidCfg actuators
ACTUATOR_LIMITS = {**{f"panda_joint{i}": (87.0, 2.175) for i in range(1, 5)},
                   **{f"panda_joint{i}": (12.0, 2.61) for i in range(5, 8)}}
AXES = {"X": np.array([1.0, 0.0, 0.0]), "Y": np.array([0.0, 1.0, 0.0]), "Z": np.array([0.0, 0.0, 1.0])}


def _transform(position, quaternion):
    t = np.eye(4)
    q = np.asarray([*quaternion.imaginary, quaternion.real], float)
    t[:3, :3] = Rotation.from_quat(q).as_matrix()
    t[:3, 3] = np.asarray(position, float)
    return t


def _write_obj(path, vertices, faces):
    with open(path, "w") as handle:
        handle.write("".join(f"v {x:.7f} {y:.7f} {z:.7f}\n" for x, y, z in vertices))
        handle.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in faces))


def _triangles(mesh):
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), int)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
    faces, start = [], 0
    for count in counts:
        face = indices[start:start + count]
        faces += [(face[0], face[k], face[k + 1]) for k in range(1, count - 1)]
        start += count
    return np.asarray(faces, int).reshape(-1, 3)


def extract(usd_path, out_dir):
    from pxr import Usd, UsdGeom, UsdPhysics
    out = Path(out_dir)
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.Open(str(usd_path))
    if UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        raise ValueError("expected a metre-unit robot USD")
    cache = UsdGeom.XformCache()
    bodies, joints = {}, []
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and str(prim.GetPath()).startswith("/panda/"):
            name = prim.GetName()
            if name in bodies:
                raise ValueError(f"duplicate body name {name}")
            world = np.array(cache.GetLocalToWorldTransform(prim)).T
            vertices, faces = [], []
            for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
                if not child.IsA(UsdGeom.Mesh):
                    continue
                if child != prim and any(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in _between(prim, child)):
                    continue  # a nested body's mesh
                mesh = UsdGeom.Mesh(child)
                points = np.asarray(mesh.GetPointsAttr().Get(), float)
                to_body = np.linalg.inv(world) @ np.array(cache.GetLocalToWorldTransform(child)).T
                local = (to_body @ np.c_[points, np.ones(len(points))].T).T[:, :3]
                faces.append(_triangles(mesh) + sum(len(v) for v in vertices))
                vertices.append(local)
            entry = {"path": str(prim.GetPath()), "usd_default_pose_world": world.tolist()}
            if vertices:
                _write_obj(out / "meshes" / f"{name}.obj", np.concatenate(vertices), np.concatenate(faces))
                entry["mesh"] = f"meshes/{name}.obj"
            bodies[name] = entry
        elif prim.IsA(UsdPhysics.Joint) and str(prim.GetPath()).startswith("/panda/"):
            joint = UsdPhysics.Joint(prim)
            b0, b1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            if not b0 or not b1:
                continue  # the articulation's root joint
            frame0 = _transform(joint.GetLocalPos0Attr().Get(), joint.GetLocalRot0Attr().Get())
            frame1 = _transform(joint.GetLocalPos1Attr().Get(), joint.GetLocalRot1Attr().Get())
            entry = {"name": prim.GetName(), "type": prim.GetTypeName(), "parent": b0[0].name, "child": b1[0].name,
                     "parent_to_child_q0": (frame0 @ np.linalg.inv(frame1)).tolist(),
                     "child_frame_origin": list(map(float, joint.GetLocalPos1Attr().Get()))}
            if prim.IsA(UsdPhysics.RevoluteJoint):
                revolute = UsdPhysics.RevoluteJoint(prim)
                entry["axis_child"] = (frame1[:3, :3] @ AXES[revolute.GetAxisAttr().Get()]).tolist()
                entry["limit_rad"] = [float(np.radians(revolute.GetLowerLimitAttr().Get())),
                                      float(np.radians(revolute.GetUpperLimitAttr().Get()))]
            joints.append(entry)
    description = {"source_usd": str(usd_path), "bodies": bodies, "joints": joints}
    (out / "description.json").write_text(json.dumps(description, indent=1))
    return description


def _between(ancestor, prim):
    parent = prim.GetParent()
    while parent and parent != ancestor:
        yield parent
        parent = parent.GetParent()


def _origin(transform):
    rpy = Rotation.from_matrix(np.asarray(transform)[:3, :3]).as_euler("xyz")
    xyz = np.asarray(transform)[:3, 3]
    return f'<origin xyz="{xyz[0]:.9g} {xyz[1]:.9g} {xyz[2]:.9g}" rpy="{rpy[0]:.9g} {rpy[1]:.9g} {rpy[2]:.9g}"/>'


def planning_urdf(description, out_dir, gripper_poses):
    """``gripper_poses``: {body: 4x4 pose in base_link's frame}, measured in Isaac with the gripper open."""
    out = Path(out_dir)
    joints = {j["name"]: j for j in description["joints"]}
    links = list(ARM_LINKS) + [GRIPPER_ROOT] + [b for b in gripper_poses if b != GRIPPER_ROOT]
    lines = ['<?xml version="1.0"?>', '<robot name="robolab_droid">']
    for link in links:
        mesh = description["bodies"].get(link, {}).get("mesh")
        lines.append(f'  <link name="{link}">')
        if mesh:
            geometry = f'<geometry><mesh filename="{(out / mesh).resolve()}"/></geometry>'
            lines.append(f'    <visual><origin xyz="0 0 0" rpy="0 0 0"/>{geometry}</visual>')
            lines.append(f'    <collision><origin xyz="0 0 0" rpy="0 0 0"/>{geometry}</collision>')
        lines.append('  </link>')
    for index, name in enumerate(ARM_JOINTS):
        joint = joints[name]
        if (joint["parent"], joint["child"]) != (ARM_LINKS[index], ARM_LINKS[index + 1]):
            raise ValueError(f"unexpected chain at {name}")
        if np.linalg.norm(joint["child_frame_origin"]) > 1e-6:
            raise ValueError(f"{name}: child joint frame not at the child origin")
        axis = np.asarray(joint["axis_child"])
        low, high = joint["limit_rad"]
        effort, velocity = ACTUATOR_LIMITS[name]
        lines.append(f'  <joint name="{name}" type="revolute"><parent link="{joint["parent"]}"/>'
                     f'<child link="{joint["child"]}"/>{_origin(joint["parent_to_child_q0"])}'
                     f'<axis xyz="{axis[0]:.9g} {axis[1]:.9g} {axis[2]:.9g}"/>'
                     f'<limit lower="{low:.9g}" upper="{high:.9g}" effort="{effort}" velocity="{velocity}"/></joint>')
    for name, parent, child in (("panda_joint8", "panda_link7", "panda_link8"),
                                ("panda_hand_joint", "panda_link8", GRIPPER_ROOT)):
        joint = joints[name]
        if (joint["parent"], joint["child"]) != (parent, child):
            raise ValueError(f"unexpected fixed joint {name}")
        lines.append(f'  <joint name="{name}" type="fixed"><parent link="{parent}"/><child link="{child}"/>'
                     f'{_origin(joint["parent_to_child_q0"])}</joint>')
    for body, pose in gripper_poses.items():
        if body == GRIPPER_ROOT:
            continue
        lines.append(f'  <joint name="{body}_fixed" type="fixed"><parent link="{GRIPPER_ROOT}"/><child link="{body}"/>'
                     f'{_origin(pose)}</joint>')
    lines.append('</robot>')
    path = out / "droid_planning.urdf"
    path.write_text("\n".join(lines) + "\n")
    return path
