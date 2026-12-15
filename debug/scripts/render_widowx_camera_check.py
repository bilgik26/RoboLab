# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# isort: skip_file

"""One-shot render check for WidowXThirdPersonCameraCfg's orientation - saves
the exterior camera frame so the SimplerEnv-matched viewpoint (right-rear,
looking down at the workspace) can be inspected visually.

Usage (run inside the RoboLab venv, with a GPU available):
    OMNI_KIT_ACCEPT_EULA=Y ./.venv/bin/python debug/scripts/render_widowx_camera_check.py
"""

import argparse
import os
import sys
import traceback

import cv2  # noqa: F401  must be imported before isaaclab
import torch  # noqa: F401
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.enable_cameras = True
simulation_app = AppLauncher(args_cli).app

import torch  # noqa: E402

from robolab.constants import PACKAGE_DIR  # noqa: E402
from robolab.core.environments.factory import get_envs  # noqa: E402
from robolab.core.environments.runtime import create_env  # noqa: E402
from robolab.core.observations.observation_utils import unpack_image_obs  # noqa: E402
from robolab.registrations.widowx.auto_env_registrations_ik import (  # noqa: E402
    auto_register_widowx_envs,
)


def main() -> None:
    auto_register_widowx_envs(task="BananaInBowlTask")
    env_name = get_envs(task="BananaInBowlTask")[0]
    env, env_cfg = create_env(env_name, device=args_cli.device, num_envs=1, use_fabric=True)
    output_dir = os.path.join(PACKAGE_DIR, "output", "widowx_camera_check")
    os.makedirs(output_dir, exist_ok=True)

    try:
        obs, _ = env.reset()
        action_dim = env.action_manager.total_action_dim
        zero_action = torch.zeros((1, action_dim), device=env.device)
        for _ in range(5):
            obs, _, _, _, _ = env.step(zero_action)

        policy_images = unpack_image_obs(obs)
        print(f"Environment: {env_name}")
        print(f"Image obs keys: {list(policy_images.keys())}")
        if "over_shoulder_left_camera" in policy_images:
            path = os.path.join(output_dir, "third_person.png")
            cv2.imwrite(path, policy_images["over_shoulder_left_camera"])
            print(f"Saved: {path}")
    finally:
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Terminated with error: {error}")
        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
