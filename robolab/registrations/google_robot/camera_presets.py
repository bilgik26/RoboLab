# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Google Robot-specific camera preset bundles for the policy's image observations.

The real Google Robot has one fixed head camera and no wrist camera (see
robolab/robots/google_robot.py). HEAD is the honest default. WITH_SYNTHETIC_WRIST
adds a RoboLab-only synthetic wrist camera for evaluations that want a real
wrist_cam observation instead of the pi0.5/Cosmos3 clients' masked-image
fallback for the missing wrist view - see docs/available_robots.md.

Callers pass one of these lists directly to the registration function:

    from robolab.registrations.google_robot.camera_presets import WITH_SYNTHETIC_WRIST
    auto_register_google_robot_envs(cameras=WITH_SYNTHETIC_WRIST)
"""

from robolab.robots.google_robot import HeadCameraCfg, WristCameraCfg

HEAD = [HeadCameraCfg]

WITH_SYNTHETIC_WRIST = [HeadCameraCfg, WristCameraCfg]
