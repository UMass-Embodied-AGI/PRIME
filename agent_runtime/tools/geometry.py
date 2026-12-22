import json

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


def robot_state(session, state):
    robot, state = session.robot, dict(state)
    if hasattr(robot, "finger_positions"):
        state["finger_position"] = robot.finger_positions()
    else:
        state["finger_position"] = {side: robot.engine.joint_state(joint)[0]
                                    for side, joint in zip(("left", "right"), robot.fingers)}
    pose = np.asarray(state["tcp_pose"])
    rotation = Rotation.from_quat(pose[[4, 5, 6, 3]])
    state["tcp_rotation_base"] = rotation.as_matrix().tolist()
    state["tcp_rpy_deg"] = rotation.as_euler("xyz", degrees=True).tolist()
    return state


def public_robot_state(state):
    state = dict(state)
    if "tcp_rpy_deg" in state:
        state["tcp_pose"] = [*state["tcp_pose"][:3], *state["tcp_rpy_deg"]]
        state["tcp_pose_format"] = "xyz_rpy_deg"
    return state


def export_eef(session, folder):
    """Export the robot's compiled hand/finger colliders in TCP-local metres."""
    robot = session.robot
    if hasattr(robot, "eef_components"):
        return export_compiled_eef(folder, *robot.eef_components())
    engine, scene_robot = session.env.engine, session.env.context.scene.robot
    model, data = engine.model, engine.data
    tcp = np.asarray(engine.component_pose(scene_robot.end_effector))
    bodies = []
    for body_name, finger in (("hand", None), ("left_finger", "left"), ("right_finger", "right")):
        link = engine.component(scene_robot.entity, "links", body_name)
        body = link.backend_value[1]
        axis, displacement = np.zeros(3), 0.0
        if finger is not None:
            joint = robot.fingers[0 if finger == "left" else 1]
            joint_id = joint.backend_value[1]
            # Signed opening axis: a finger whose joint opens toward negative values (robosuite's finger_joint2,
            # range [-0.04, 0]) opens along -axis, and its displacement is the opening's magnitude.
            sign = 1.0 if model.jnt_range[joint_id, 1] > 0 else -1.0
            axis = sign * (data.xmat[body].reshape(3, 3) @ model.jnt_axis[joint_id])
            displacement = sign * engine.joint_state(joint)[0]
        bodies.append((body_name, body, finger, axis, displacement))
    return export_compiled_eef(folder, model, data, tcp, bodies)


def export_compiled_eef(folder, model, data, tcp, bodies):
    tcp = np.asarray(tcp)
    rotation = Rotation.from_quat(tcp[[4, 5, 6, 3]]).as_matrix()
    arrays, components = {}, []
    for body_name, body, finger, axis, displacement in bodies:
        for geom in np.flatnonzero(model.geom_bodyid == body):
            if not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
                continue
            kind = model.geom_type[geom]
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh_id = model.geom_dataid[geom]
                va, vn = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
                fa, fn = model.mesh_faceadr[mesh_id], model.mesh_facenum[mesh_id]
                mesh = trimesh.Trimesh(model.mesh_vert[va:va+vn].copy(),
                    model.mesh_face[fa:fa+fn].copy(), process=False).convex_hull
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                mesh = trimesh.creation.box(extents=2*model.geom_size[geom])
            else:
                raise ValueError(f"Unsupported EEF collider {geom}: {kind}")
            world = mesh.vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
            closed = (world - displacement*axis - tcp[:3]) @ rotation
            key = f"component_{len(components)}"
            arrays[key+"_vertices"], arrays[key+"_faces"] = closed, mesh.faces
            components.append({"name": key, "body": body_name, "finger": finger,
                "opening_axis_tcp": (axis @ rotation).tolist(),
                "source": "existing compiled robot collision geometry", "geom_id": int(geom)})
    np.savez_compressed(folder/"eef.npz", **arrays)
    (folder/"eef.json").write_text(json.dumps({"frame": "tcp", "units": "metres",
        "source": "compiled robot collision geometry", "components": components}, indent=2))
