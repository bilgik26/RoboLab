# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Joint-position RoboLab registration for the bimanual Franka Panda (RoboMind dual-arm)."""

from robolab.constants import DEFAULT_TASK_SUBFOLDERS, TASK_DIR


def auto_register_franka_bimanual_envs(
    task_dirs=DEFAULT_TASK_SUBFOLDERS,
    task=None,
    cameras=None,
):
    """Automatically discover and register tasks for the bimanual Franka Panda.

    Args:
        task_dirs: Subdirectories to search for tasks.
        task: If provided, only register the specified task(s) instead of discovering
              all tasks. Accepts a single task name/filename/path (str) or a list of them.
        cameras: List of camera config classes observed by the policy. Pass one of
              the presets from ``camera_presets`` (e.g. ``BOTH_WRISTS_LEFT``,
              ``BOTH_WRISTS_LEFT_RIGHT``) or your own list. Defaults to
              ``BOTH_WRISTS_LEFT``. The viewport camera is attached separately
              for video recording.
    """
    from robolab.core.environments.factory import auto_discover_and_create_cfgs
    from robolab.core.observations.observation_utils import (
        generate_image_obs_from_cameras,
        generate_obs_cfg,
    )
    from robolab.registrations.franka_bimanual.camera_presets import BOTH_WRISTS_LEFT
    from robolab.robots.franka_bimanual import (
        FrankaBimanualCfg,
        FrankaBimanualJointPositionActionCfg,
        FrankaBimanualProprioceptionObservationCfg,
        WristCameraLeftCfg,
        WristCameraRightCfg,
        contact_gripper,
    )
    from robolab.variations.backgrounds import HomeOfficeBackgroundCfg
    from robolab.variations.camera import EgocentricMirroredCameraCfg
    from robolab.variations.lighting import SphereLightCfg

    if cameras is None:
        cameras = BOTH_WRISTS_LEFT

    ViewportCameraCfg = generate_image_obs_from_cameras([EgocentricMirroredCameraCfg])
    ImageObsCfg = generate_image_obs_from_cameras(cameras)
    ObservationCfg = generate_obs_cfg(
        {
            "image_obs": ImageObsCfg(),
            "proprio_obs": FrankaBimanualProprioceptionObservationCfg(),
            "viewport_cam": ViewportCameraCfg(),
        }
    )

    # Both wrist cameras are already attached through FrankaBimanualCfg (mounted
    # on each arm's gripper). Adding their wrappers here would try to spawn
    # them before the parent arm prims exist.
    scene_cameras = [c for c in cameras if c not in (WristCameraLeftCfg, WristCameraRightCfg)]

    auto_discover_and_create_cfgs(
        task_dir=TASK_DIR,
        task_subdirs=task_dirs,
        tasks=task,
        pattern="*.py",
        env_postfix="FrankaBimanual",
        observations_cfg=ObservationCfg(),
        actions_cfg=FrankaBimanualJointPositionActionCfg(),
        robot_cfg=FrankaBimanualCfg,
        camera_cfg=[*scene_cameras, EgocentricMirroredCameraCfg],
        lighting_cfg=SphereLightCfg,
        background_cfg=HomeOfficeBackgroundCfg,
        contact_gripper=contact_gripper,
        dt=1 / (60 * 2),
        render_interval=8,
        decimation=8,
        seed=1,
    )
