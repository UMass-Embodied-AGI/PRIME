"""RoboLab task registration for PRIME: RoboLab's DROID joint-position registration (auto_register_droid_envs)
with depth on both policy cameras and lazy sensor updates off (so depth renders headless).

register() must run after Isaac Lab's AppLauncher has started.
"""
from __future__ import annotations

import copy


def droid_cfg_with_wrist_depth():
    from isaaclab.sensors import TiledCameraCfg
    from isaaclab.utils import configclass
    from robolab.robots import droid

    wrist = copy.deepcopy(droid._WRIST_CAM)
    if "depth" not in wrist.data_types:
        wrist.data_types = [*wrist.data_types, "depth"]

    @configclass
    class DroidWristDepthCfg(droid.DroidCfg):
        wrist_cam: TiledCameraCfg = wrist

    for label in ("table_fixture", "ee_recorder_bodies"):
        setattr(DroidWristDepthCfg, label, getattr(droid.DroidCfg, label))
    return DroidWristDepthCfg, wrist


def register(task):
    from isaaclab.utils import configclass
    from robolab.constants import TASK_DIR, DEFAULT_TASK_SUBFOLDERS
    from robolab.core.environments.factory import auto_discover_and_create_cfgs
    from robolab.core.observations.observation_utils import generate_image_obs_from_cameras, generate_obs_cfg
    from robolab.robots.droid import DroidJointPositionActionCfg, ProprioceptionObservationCfg, contact_gripper
    from robolab.variations.backgrounds import HomeOfficeBackgroundCfg
    from robolab.variations.camera import EgocentricMirroredCameraCfg, OverShoulderLeftCameraCfg, with_depth
    from robolab.variations.lighting import SphereLightCfg

    robot_cfg, wrist = droid_cfg_with_wrist_depth()

    @configclass
    class WristDepthCameraCfg:  # exposes wrist_cam (with depth) to the image observations only, as WristCameraCfg does
        wrist_cam = wrist

    shoulder = with_depth(OverShoulderLeftCameraCfg)
    ImageObsCfg = generate_image_obs_from_cameras([shoulder, WristDepthCameraCfg])
    ViewportCameraCfg = generate_image_obs_from_cameras([EgocentricMirroredCameraCfg])
    ObservationCfg = generate_obs_cfg({"image_obs": ImageObsCfg(), "proprio_obs": ProprioceptionObservationCfg(),
                                       "viewport_cam": ViewportCameraCfg()})
    auto_discover_and_create_cfgs(
        task_dir=TASK_DIR, task_subdirs=DEFAULT_TASK_SUBFOLDERS, tasks=task, pattern="*.py",
        env_prefix="", env_postfix="",
        observations_cfg=ObservationCfg(), actions_cfg=DroidJointPositionActionCfg(), robot_cfg=robot_cfg,
        camera_cfg=[shoulder, EgocentricMirroredCameraCfg], lighting_cfg=SphereLightCfg,
        background_cfg=HomeOfficeBackgroundCfg, contact_gripper=contact_gripper,
        lazy_sensor_update=False, object_state_obs=False,
        # auto_register_droid_envs's physics and rates: 120 Hz physics, 15 Hz control, rendering every control step
        dt=1 / (60 * 2), render_interval=8, decimation=8, seed=1)
