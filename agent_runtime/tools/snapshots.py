"""Observation snapshots for python_exec: what get_observation() and get_cloud() read in the worker.

Each snapshot is a folder observation_data/<observation_id>/ with the camera images, calibration and each camera's
measured point cloud (visible surfaces only; the simulator's robot segmentation removes the robot, nothing else)."""
import base64
import io
import json

import mujoco
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from .geometry import export_eef, public_robot_state


def unproject_image(frame, rgb, keep):
    """The robot-base points, colours and source pixels (u, v) of the valid depth pixels of ``frame`` in ``keep``."""
    depth = np.asarray(frame.depth_m)
    yy, xx = np.indices(depth.shape)
    valid = np.isfinite(depth) & (depth > frame.near_m) & (depth < frame.far_m) & keep
    uv = np.column_stack((xx[valid], yy[valid]))
    rays = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(frame.intrinsics).T
    camera = rays * (depth[valid] / rays[:, 2])[:, None]
    xyz = camera @ frame.camera_to_base[:3, :3].T + frame.camera_to_base[:3, 3]
    return xyz, np.asarray(rgb)[valid, :3], uv


def dilate_robot_mask(mask, pixels):
    mask = np.asarray(mask, bool)
    if pixels == 0 or not mask.any():
        return mask.copy()
    return distance_transform_edt(~mask) <= pixels


def robot_mask_dilation(session):
    """benchmark.robot_mask_dilation_px of a benchmark env (required, no default); 0 for a sim_envs env."""
    if not hasattr(session.env, 'robot_mask_dilation_px'):
        return 0
    value = session.env.robot_mask_dilation_px
    if value is None:
        raise ValueError('benchmark.robot_mask_dilation_px is not set: the observed-cloud export needs it stated in '
                         'the benchmark block (no default; 0 removes only the segmented robot pixels)')
    if type(value) is not int or value < 0:
        raise ValueError('benchmark.robot_mask_dilation_px must be a nonnegative integer (pixels)')
    return value


def voxel_representatives(xyz):
    """Indices of one point per occupied 1 mm voxel (the first), keeping the measured coordinates."""
    return np.unique(np.floor(xyz / .001).astype(np.int64), axis=0, return_index=True)[1]


def robot_geoms(session):
    model, entity = session.env.engine.model, session.env.context.scene.robot.entity
    if hasattr(entity, 'value'):
        body = model.body(entity.value).id
    else:  # an env whose engine names its components itself (benchmark_envs/libero.py): its hand link
        body = session.env.engine.component(entity, 'links', 'hand').backend_value[1]
    while model.body_parentid[body] != 0:
        body = model.body_parentid[body]
    bodies = {int(body)}
    for b in range(model.nbody):
        if int(model.body_parentid[b]) in bodies:
            bodies.add(b)
    return np.flatnonzero(np.isin(model.geom_bodyid, list(bodies)))


def segment_robot(session, geoms):
    renderer = session.robot._depth_renderer
    renderer.enable_segmentation_rendering()
    try:
        segmentation = renderer.render().copy()
    finally:
        renderer.disable_segmentation_rendering()
    return (segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(segmentation[..., 0], geoms)


class ObservedSnapshots:
    def __init__(self, session, folder):
        self.session, self.folder, self.saved = session, folder, set()
        self.robot_mask_dilation_px = robot_mask_dilation(session)
        export_eef(session, folder)

    def save(self, observation):
        identity = observation.data['observation_id']
        if identity in self.saved:
            return
        s, config = self.session, self.session.config.code
        # a benchmark adapter renders its own robot mask; a MuJoCo sim's is segmented here
        own_mask = hasattr(s.robot, 'render_robot_mask')
        geoms = None if own_mask else robot_geoms(s)
        folder = self.folder / identity
        folder.mkdir()
        metadata = {'rgb': {}, 'cameras': {}}
        for name in s.config.observation_cameras:
            frame = s.robot.capture_depth(name, s.control_steps)
            if s.measurement is not None:
                frame = s.measurement(frame)
                if frame.source_control_step != s.control_steps:
                    raise ValueError('Measurement hook returned a stale depth frame')
            segmented = np.asarray(s.robot.render_robot_mask(name) if own_mask else segment_robot(s, geoms), bool)
            # removed as robot: the segmentation and, by benchmark.robot_mask_dilation_px, the pixels around it
            is_robot = dilate_robot_mask(segmented, self.robot_mask_dilation_px)
            rgb = np.asarray(Image.open(io.BytesIO(base64.b64decode(observation.images[name].split(',', 1)[1]))))
            if config.depth:
                xyz, color, uv = unproject_image(frame, rgb, ~is_robot)
                # this camera's points alone (no cross-camera merging, so every point keeps its own camera's pixel)
                ids = np.sort(voxel_representatives(xyz))
                path = f'{name}_cloud.npz'
                np.savez_compressed(folder / path, xyz=np.asarray(xyz[ids], np.float32), rgb=color[ids],
                                    pixel_uv=np.asarray(uv[ids], np.int16))
                metadata.setdefault('camera_clouds', {})[name] = path
            np.save(folder / f'{name}.npy', rgb)
            metadata['rgb'][name] = f'{name}.npy'
            metadata['cameras'][name] = {'intrinsics': np.asarray(frame.intrinsics).tolist(),
                                         'camera_to_base': np.asarray(frame.camera_to_base).tolist()}
        metadata.update(observation_id=identity, control_step=s.control_steps,
                        robot=public_robot_state(observation.data['robot']), labels={}, frame='robot_base',
                        units='metres', pixel_uv='cloud.npz', source='current_registered_RGBD_visible_surfaces_only',
                        robot_filter='simulator_robot_only_segmentation', sampling_spacing_m=.001,
                        unknown_space='not observed; no occupancy completion')
        if not config.depth:
            metadata.update(pixel_uv=None, source='current_RGB_with_calibration_only (code.depth off)')
            for key in ('sampling_spacing_m', 'unknown_space'):
                metadata.pop(key)
        if observation.data.get('robots'):
            metadata['robots'] = {side: public_robot_state(state) for side, state in observation.data['robots'].items()}
        (folder / 'observation.json').write_text(json.dumps(metadata))
        self.saved.add(identity)
