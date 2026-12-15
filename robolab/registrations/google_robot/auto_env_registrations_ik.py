# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""EE-pose (differential IK) RoboLab registration for Google Robot.

No pi0.5/Cosmos3 checkpoint targets the Fractal action space (see
docs/available_robots.md), so this only registers an absolute end-effector
pose action space (GoogleRobotIKActionCfg) - there is no reason to match any
particular joint-position checkpoint's action head.
"""

from robolab.constants import DEFAULT_TASK_SUBFOLDERS, TASK_DIR


def auto_register_google_robot_envs(
    task_dirs=DEFAULT_TASK_SUBFOLDERS,
    task=None,
    cameras=None,
):
    """Automatically discover and register tasks for the fixed-base Google Robot.

    Args:
        task_dirs: Subdirectories to search for tasks.
        task: If provided, only register the specified task(s) instead of discovering
              all tasks. Accepts a single task name/filename/path (str) or a list of them.
        cameras: List of camera config classes observed by the policy. Pass one of
              the presets from ``camera_presets`` (e.g. ``HEAD``,
              ``WITH_SYNTHETIC_WRIST``) or your own list. Defaults to ``HEAD``.
              The viewport camera is attached separately for video recording.
    """
    from robolab.core.environments.factory import auto_discover_and_create_cfgs
    from robolab.core.observations.observation_utils import (
        generate_image_obs_from_cameras,
        generate_obs_cfg,
    )
    from robolab.registrations.google_robot.camera_presets import HEAD
    from robolab.robots.google_robot import (
        GoogleRobotCfg,
        GoogleRobotIKActionCfg,
        HeadCameraCfg,
        ProprioceptionObservationCfg,
        WristCameraCfg,
        contact_gripper,
    )
    from robolab.variations.backgrounds import HomeOfficeBackgroundCfg
    from robolab.variations.camera import EgocentricMirroredWideAngleHighCameraCfg
    from robolab.variations.lighting import SphereLightCfg

    if cameras is None:
        cameras = HEAD

    ViewportCameraCfg = generate_image_obs_from_cameras(
        [EgocentricMirroredWideAngleHighCameraCfg]
    )
    ImageObsCfg = generate_image_obs_from_cameras(cameras)
    ObservationCfg = generate_obs_cfg(
        {
            "image_obs": ImageObsCfg(),
            "proprio_obs": ProprioceptionObservationCfg(),
            "viewport_cam": ViewportCameraCfg(),
        }
    )

    # head_cam / wrist_cam are already attached through GoogleRobotCfg. Adding
    # their wrapper here would try to spawn them before link_head_tilt /
    # link_gripper exist.
    scene_cameras = [c for c in cameras if c not in (HeadCameraCfg, WristCameraCfg)]

    auto_discover_and_create_cfgs(
        task_dir=TASK_DIR,
        task_subdirs=task_dirs,
        tasks=task,
        pattern="*.py",
        env_postfix="GoogleRobotIK",
        observations_cfg=ObservationCfg(),
        actions_cfg=GoogleRobotIKActionCfg(),
        robot_cfg=GoogleRobotCfg,
        camera_cfg=[*scene_cameras, EgocentricMirroredWideAngleHighCameraCfg],
        lighting_cfg=SphereLightCfg,
        background_cfg=HomeOfficeBackgroundCfg,
        contact_gripper=contact_gripper,
        dt=1 / 120,
        render_interval=8,
        decimation=8,
        seed=1,
    )
