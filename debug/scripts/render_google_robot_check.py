# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# isort: skip_file

"""One-shot render check for Google Robot's root placement (root_z_above_ground,
init_state x/y) - saves a viewport frame and the head_cam frame so groundedness
and table clearance/reach can be inspected visually.

Usage (run inside the RoboLab venv, with a GPU available):
    OMNI_KIT_ACCEPT_EULA=Y ./.venv/bin/python debug/scripts/render_google_robot_check.py
"""

import argparse
import os
import sys
import traceback

import cv2  # noqa: F401  must be imported before isaaclab
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.enable_cameras = True
simulation_app = AppLauncher(args_cli).app

from robolab.constants import PACKAGE_DIR  # noqa: E402
from robolab.core.environments.factory import get_envs  # noqa: E402
from robolab.core.environments.runtime import create_env  # noqa: E402
from robolab.core.observations.observation_utils import (
    unpack_image_obs,
    unpack_viewport_cams,
)  # noqa: E402
from robolab.registrations.google_robot.auto_env_registrations_ik import (  # noqa: E402
    auto_register_google_robot_envs,
)


def main() -> None:
    auto_register_google_robot_envs(task="BananaInBowlTask")
    env_name = get_envs(task="BananaInBowlTask")[0]
    env, env_cfg = create_env(env_name, device=args_cli.device, num_envs=1, use_fabric=True)
    output_dir = os.path.join(PACKAGE_DIR, "output", "google_robot_placement_check")
    os.makedirs(output_dir, exist_ok=True)

    try:
        obs, _ = env.reset()
        robot = env.scene["robot"]
        print(f"Environment: {env_name}")
        print(f"Root world pos: {robot.data.root_pos_w[0].tolist()}")
        print(f"Body names: {robot.data.body_names}")

        # TiledCamera output is not populated on the reset frame itself - step
        # a few times with a zero action so the render pipeline catches up.
        import torch

        action_dim = env.action_manager.total_action_dim
        zero_action = torch.zeros((1, action_dim), device=env.device)
        for _ in range(5):
            obs, _, _, _, _ = env.step(zero_action)

        policy_images = unpack_image_obs(obs)
        viewport = unpack_viewport_cams(obs).get("combined_image")
        if viewport is not None:
            path = os.path.join(output_dir, "viewport.png")
            cv2.imwrite(path, viewport)
            print(f"Saved: {path}")
        if "head_cam" in policy_images:
            path = os.path.join(output_dir, "head_cam.png")
            cv2.imwrite(path, policy_images["head_cam"])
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
