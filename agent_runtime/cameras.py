from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class DepthFrame:
    """A registered depth image in OpenCV camera axes (+x right, +y down, +z forward); depth is optical z in metres."""
    depth_m: Any
    intrinsics: Any
    camera_to_base: Any
    source_control_step: int
    near_m: float = 0.0
    far_m: float = float('inf')
    camera: str = ''  # lets a per-camera measurement model apply


def camera_calibration(camera, height, width):
    """Extract pinhole calibration from the exact low-level rendering camera.

    MuJoCo averages its two GL cameras for mono output. Pixel integer (0,0)
    addresses the top-left pixel center, so principal points include -0.5.
    Source: mujoco.readthedocs.io/en/latest/programming/visualization.html
    """
    import numpy as np
    if camera.orthographic:
        raise ValueError('camera_calibration requires a perspective camera')
    near, far = float(camera.frustum_near), float(camera.frustum_far)
    span = float(camera.frustum_top - camera.frustum_bottom)
    if near <= 0 or span <= 0 or far <= near:
        raise ValueError('Invalid camera frustum')
    focal = height * near / span
    k = np.array([[focal, 0, (width-1)/2 - camera.frustum_center * focal / near],
                  [0, focal, height * camera.frustum_top / span - .5], [0, 0, 1.]])
    forward = np.asarray(camera.forward, dtype=float).copy()
    forward /= np.linalg.norm(forward)
    up = np.asarray(camera.up, dtype=float).copy()
    up -= up.dot(forward) * forward
    up /= np.linalg.norm(up)
    right = np.cross(forward, up)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((right, -up, forward))
    transform[:3, 3] = camera.pos
    return k, transform, near, far


def make_depth_renderer(engine):
    """Single-sample depth avoids MSAA's off-center depth resolve."""
    import mujoco
    samples = engine.model.vis.quality.offsamples
    engine.model.vis.quality.offsamples = 0
    try:
        height, width = engine.image_size
        return mujoco.Renderer(engine.model, height=height, width=width)
    finally:
        engine.model.vis.quality.offsamples = samples


def capture_depth(renderer, depth_renderer, data):
    """Depth seen by ``renderer``'s current (RGB) camera, rendered with ``depth_renderer`` (make_depth_renderer)."""
    import mujoco
    camera = mujoco.mjv_averageCamera(renderer.scene.camera[0], renderer.scene.camera[1])
    k, camera_to_world, near, far = camera_calibration(camera, renderer.height, renderer.width)
    depth_renderer.update_scene(data, camera=-1, scene_option=renderer._scene_option)
    for target in depth_renderer.scene.camera:
        for name in ('pos', 'forward', 'up'):
            getattr(target, name)[:] = getattr(camera, name)
        for name in ('frustum_center', 'frustum_width', 'frustum_top', 'frustum_bottom',
                     'frustum_near', 'frustum_far', 'orthographic'):
            setattr(target, name, getattr(camera, name))
    depth_renderer.enable_depth_rendering()
    try:
        depth = depth_renderer.render().copy()
    finally:
        depth_renderer.disable_depth_rendering()
    return depth, k, camera_to_world, near, far


class WristCamera:
    # Intrinsics and mount of a real Franka wrist camera: rotation Rx(pi) @ Rz(pi/2), translation in hand axes.
    # Preserve vertical field of view; square images crop the horizontal view.
    mount_position = (0.065, 0.0, -0.02)
    mount_rotation = ((0., -1., 0.), (-1., 0., 0.), (0., 0., -1.))
    reference_height = 720
    reference_fy = 620.0

    def __init__(self, engine, hand):
        self.engine, self.hand = engine, hand
        self.renderer = None

    def world_frame(self):
        import numpy as np
        from scipy.spatial.transform import Rotation
        pose = np.asarray(self.engine.component_pose(self.hand))
        rotation = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        camera_rotation = rotation @ np.asarray(self.mount_rotation, dtype=float)
        position = pose[:3] + rotation @ np.asarray(self.mount_position, dtype=float)
        return position, -camera_rotation[:, 2], camera_rotation[:, 1]

    def render(self):
        import mujoco
        import numpy as np
        if self.renderer is None:
            height, width = self.engine.image_size
            self.renderer = mujoco.Renderer(self.engine.model, height=height, width=width)
        self.renderer.update_scene(self.engine.data, camera=-1)
        position, forward, up = self.world_frame()
        for camera in self.renderer.scene.camera:
            camera.pos[:] = position
            camera.forward[:] = forward
            camera.up[:] = up
            camera.frustum_center = 0
            camera.frustum_top = camera.frustum_near * self.reference_height / (2 * self.reference_fy)
            camera.frustum_bottom = -camera.frustum_top
            camera.orthographic = 0
        return np.asarray(self.renderer.render(), dtype=np.uint8).copy()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
