# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Kinova-specific camera preset bundles for the policy's image observations.

Mirrors ``robolab.registrations.droid.camera_presets``: each preset is a list
of camera config classes that feed both the scene (``camera_cfg=``) and the
image observation group (via ``generate_image_obs_from_cameras``). The
over-shoulder cameras are scene-mounted (not attached to the robot body), so
the same config classes DROID uses apply unchanged; only the wrist camera is
Kinova-specific (mounted to ``bracelet_link``).

Callers pass one of these lists directly to the registration function:

    from robolab.registrations.kinova.camera_presets import WRIST_LEFT_RIGHT
    auto_register_kinova_envs(cameras=WRIST_LEFT_RIGHT)
"""

from robolab.robots.kinova_gen3 import KinovaWristCameraCfg
from robolab.variations.camera import OverShoulderLeftCameraCfg, OverShoulderRightCameraCfg

WRIST = [KinovaWristCameraCfg]

WRIST_LEFT = [
    OverShoulderLeftCameraCfg,
    KinovaWristCameraCfg,
]

WRIST_RIGHT = [
    OverShoulderRightCameraCfg,
    KinovaWristCameraCfg,
]

WRIST_LEFT_RIGHT = [
    OverShoulderLeftCameraCfg,
    OverShoulderRightCameraCfg,
    KinovaWristCameraCfg,
]
