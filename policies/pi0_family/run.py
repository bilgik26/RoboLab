# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate the Pi0 family of policy backends across registered tasks.

Covers pi0, pi0_fast, pi05, paligemma, and paligemma_fast — all served by
:class:`Pi0DroidJointposClient`, with per-variant defaults selected via
``--policy``.
"""

import argparse
import sys
import traceback

import cv2  # noqa: F401 -- must import this before isaaclab. Do not remove
from isaaclab.app import AppLauncher

PI0_VARIANTS = ["pi0", "pi0_fast", "pi05", "paligemma", "paligemma_fast"]

parser = argparse.ArgumentParser(description="Evaluate a Pi0-family policy backend.")
parser.add_argument("--policy", choices=PI0_VARIANTS, default="pi05",
                    help=("Which Pi0-family variant to evaluate (default: pi05). "
                          "Selects per-variant defaults inside Pi0DroidJointposClient."))
parser.add_argument("--robot", choices=["droid", "kinova", "bimanual_franka", "google_robot", "widowx"],
                    default="droid",
                    help=("Which robot embodiment to evaluate against (default: droid). "
                          "droid/kinova expose the same observation/action contract "
                          "(over_shoulder_left_camera, wrist_cam, 7-dof arm_joint_pos, "
                          "gripper_pos), so Pi0DroidJointposClient is reused unchanged. "
                          "bimanual_franka (RoboMind dual-arm) queries two independent "
                          "Pi0DroidJointposClient instances, one per arm -- see "
                          "robolab/eval/bimanual_client.py; no bimanual-trained checkpoint "
                          "is publicly available, so this only verifies the pipeline. "
                          "google_robot/widowx (SimplerEnv Fractal/Bridge embodiments) have no "
                          "wrist camera and no pi0.5 checkpoint trained on their action space -- "
                          "point --remote-host/--remote-port at a pi05_droid (NOT "
                          "pi05_droid_jointpos) server; see docs/available_robots.md. Their "
                          "returned action is only meaningful against GoogleRobotIKActionCfg / "
                          "WidowXIKActionCfg (EE-pose), so this is pipeline verification, not a "
                          "checkpoint this embodiment was ever trained for."))
parser.add_argument("--wrist-cam", "--wrist_cam", choices=["none", "synthetic"], default="none",
                    help=("google_robot/widowx only (default: none). 'none' sends a masked "
                          "(all-zero) placeholder for the missing wrist_cam image -- the only "
                          "option the pi0.5 wire format supports, since image_mask is fixed "
                          "server-side (see policies/pi0_family/client.py). 'synthetic' attaches "
                          "a RoboLab-added camera near the gripper (not present on the real "
                          "robot) and sends that instead."))
parser.add_argument("--remote-host", "--remote_host", type=str, default="localhost",
                    help="Remote host for policy server (default: localhost).")
parser.add_argument("--remote-port", "--remote_port", type=int, default=8000,
                    help="Remote port for policy server (default: 8000).")
parser.add_argument("--remote-uri", "--remote_uri", type=str, default=None,
                    help=("Full WebSocket URI for policy server, e.g. wss://host.lepton.run. "
                          "Overrides --remote-host and --remote-port when set."))
parser.add_argument("--open-loop-horizon", "--open_loop_horizon", type=int, default=None,
                    help=("Number of actions to execute from each predicted chunk before "
                          "requesting a new one. If omitted, the client uses its per-variant "
                          "default. Must match the model's action_horizon for best performance."))
parser.add_argument("--enable-verbose", "--enable_verbose", action="store_true",
                    help="Verbose output (default: False).")
parser.add_argument("--enable-debug", "--enable_debug", action="store_true",
                    help="Debug output (default: False).")
parser.add_argument("--record-image-data", "--record_image_data", action="store_true",
                    help="Enable proprio image data recording (default: False).")
parser.add_argument("--randomize-background", "--randomize_background", action="store_true",
                    help=("Sample a random non-default background per task at registration time. "
                          "Each registered env gets one fixed background; the chosen texture is "
                          "recorded in the per-task env_cfg.json."))
parser.add_argument("--background-seed", "--background_seed", type=int, default=None,
                    help="Seed for reproducible per-task background sampling. Used with --randomize-background.")

from robolab.eval.runner import add_common_eval_args, run_evaluation  # noqa: E402

add_common_eval_args(parser)
AppLauncher.add_app_launcher_args(parser)

args_cli, _ = parser.parse_known_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import robolab.constants  # noqa: E402

from policies.pi0_family.client import Pi0DroidJointposClient  # noqa: E402

robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = args_cli.enable_subtask
robolab.constants.RECORD_IMAGE_DATA = args_cli.record_image_data
robolab.constants.VERBOSE = args_cli.enable_verbose
robolab.constants.DEBUG = args_cli.enable_debug

if args_cli.robot == "kinova":
    from robolab.registrations.kinova.auto_env_registrations_jointpos import auto_register_kinova_envs

    auto_register_kinova_envs(task_dirs=args_cli.task_dirs, task=args_cli.task)
elif args_cli.robot == "bimanual_franka":
    from robolab.registrations.franka_bimanual.auto_env_registrations_jointpos import (
        auto_register_franka_bimanual_envs,
    )

    auto_register_franka_bimanual_envs(task_dirs=args_cli.task_dirs, task=args_cli.task)
elif args_cli.robot == "google_robot":
    from robolab.registrations.google_robot.auto_env_registrations_ik import auto_register_google_robot_envs
    from robolab.registrations.google_robot.camera_presets import HEAD, WITH_SYNTHETIC_WRIST

    auto_register_google_robot_envs(
        task_dirs=args_cli.task_dirs,
        task=args_cli.task,
        cameras=WITH_SYNTHETIC_WRIST if args_cli.wrist_cam == "synthetic" else HEAD,
    )
elif args_cli.robot == "widowx":
    from robolab.registrations.widowx.auto_env_registrations_ik import auto_register_widowx_envs
    from robolab.registrations.widowx.camera_presets import LEFT_RIGHT, WITH_SYNTHETIC_WRIST

    auto_register_widowx_envs(
        task_dirs=args_cli.task_dirs,
        task=args_cli.task,
        cameras=WITH_SYNTHETIC_WRIST if args_cli.wrist_cam == "synthetic" else LEFT_RIGHT,
    )
else:
    from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs

    auto_register_droid_envs(
        task_dirs=args_cli.task_dirs,
        task=args_cli.task,
        randomize_background=args_cli.randomize_background,
        background_seed=args_cli.background_seed,
    )


def make_client(args: argparse.Namespace):
    kwargs = dict(
        remote_host=args.remote_host,
        remote_port=args.remote_port,
        remote_uri=args.remote_uri,
        open_loop_horizon=args.open_loop_horizon,
        policy_variant=args.policy,
    )
    if args.robot == "google_robot":
        kwargs["exterior_camera_key"] = "head_cam"
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    if args.robot == "bimanual_franka":
        from robolab.eval.bimanual_client import BimanualDualClient

        return BimanualDualClient(Pi0DroidJointposClient, **kwargs)
    return Pi0DroidJointposClient(**kwargs)


def main() -> None:
    run_evaluation(args_cli, policy=args_cli.policy, client_factory=make_client)
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\033[96m[RoboLab] Terminated with error: {e}\033[0m")
        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
