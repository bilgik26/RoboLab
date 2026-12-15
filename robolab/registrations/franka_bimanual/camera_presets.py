# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bimanual-Franka-specific camera preset bundles for the policy's image observations.

Both wrist cameras are always included (one per arm); presets vary in how
many shared exterior over-shoulder cameras are added on top, mirroring
robolab/registrations/droid/camera_presets.py.
"""

from robolab.robots.franka_bimanual import WristCameraLeftCfg, WristCameraRightCfg
from robolab.variations.camera import OverShoulderLeftCameraCfg, OverShoulderRightCameraCfg

BOTH_WRISTS = [WristCameraLeftCfg, WristCameraRightCfg]

BOTH_WRISTS_LEFT = [
    OverShoulderLeftCameraCfg,
    WristCameraLeftCfg,
    WristCameraRightCfg,
]

BOTH_WRISTS_LEFT_RIGHT = [
    OverShoulderLeftCameraCfg,
    OverShoulderRightCameraCfg,
    WristCameraLeftCfg,
    WristCameraRightCfg,
]
