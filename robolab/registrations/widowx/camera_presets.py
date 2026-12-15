# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
WidowX-specific camera preset bundles for the policy's image observations.

The real WidowX/Bridge setup has no onboard camera at all (see
robolab/robots/widowx.py); the exterior view is a single scene-mounted
camera (not attached to the robot body), matched to SimplerEnv's
"3rd_view_camera" real-evaluation setup - see
robolab.variations.camera.WidowXThirdPersonCameraCfg for the exact
position/orientation/intrinsics derivation. It exposes the observation key
over_shoulder_left_camera, which is both the pi0.5 client's default
exterior_camera_key and the Cosmos3 client's default left_camera_key, so no
right_camera_key is registered - the Cosmos3 client already handles a
missing right camera by masking (same as Google Robot's single-camera setup).
WITH_SYNTHETIC_WRIST additionally adds a RoboLab-only synthetic wrist
camera for evaluations that want a real wrist_cam observation instead of the
clients' masked-image fallback - see docs/available_robots.md.

Callers pass one of these lists directly to the registration function:

    from robolab.registrations.widowx.camera_presets import WITH_SYNTHETIC_WRIST
    auto_register_widowx_envs(cameras=WITH_SYNTHETIC_WRIST)
"""

from robolab.robots.widowx import WristCameraCfg
from robolab.variations.camera import WidowXThirdPersonCameraCfg

LEFT_RIGHT = [WidowXThirdPersonCameraCfg]

WITH_SYNTHETIC_WRIST = [WidowXThirdPersonCameraCfg, WristCameraCfg]
