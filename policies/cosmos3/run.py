# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate the Cosmos3 policy backend across registered tasks."""

import argparse
import sys
import traceback

import cv2  # Must import this before isaaclab. Do not remove
from isaaclab.app import AppLauncher

POLICY = "cosmos3"

parser = argparse.ArgumentParser(description="Evaluate the Cosmos3 policy backend.")
parser.add_argument(
    "--remote-host", default="localhost", help="Remote host for policy server (default: localhost)."
)
parser.add_argument(
    "--remote-port", default=8000, type=int, help="Remote port for policy server (default: 8000)."
)
parser.add_argument(
    "--robot",
    choices=["droid", "kinova", "bimanual_franka", "google_robot", "widowx"],
    default="droid",
    help=(
        "Which robot embodiment to evaluate against (default: droid). kinova exposes the same "
        "observation/action contract as droid. bimanual_franka (RoboMind dual-arm) queries two "
        "independent Cosmos3Client instances, one per arm -- see robolab/eval/bimanual_client.py. "
        "google_robot/widowx (SimplerEnv Fractal/Bridge embodiments) only have an EE-pose action "
        "space and need a server started with --action-space midtrain; see "
        "docs/available_robots.md. Only droid has a checkpoint trained for it: the others verify "
        "the pipeline, not task success."
    ),
)
parser.add_argument(
    "--action-space",
    "--action_space",
    choices=["joint_pos", "midtrain"],
    default=None,
    help=(
        "Action space of the policy server; must match its --action-space. Default: midtrain "
        "(absolute EE pose, differential IK) for google_robot/widowx, joint_pos otherwise. "
        "droid supports both; kinova/bimanual_franka only joint_pos. For midtrain, start the server "
        "with --action-space midtrain --action-dim 10."
    ),
)
parser.add_argument(
    "--wrist-cam",
    "--wrist_cam",
    choices=["none", "synthetic"],
    default="none",
    help=(
        "google_robot/widowx only (default: none). 'none' sends zeros for the missing wrist view. "
        "'synthetic' attaches a RoboLab-added camera near the gripper (not present on the real "
        "robot) and sends that instead."
    ),
)

from robolab.eval.runner import add_common_eval_args, run_evaluation

add_common_eval_args(parser)
AppLauncher.add_app_launcher_args(parser)

args_cli = parser.parse_args()
args_cli.enable_cameras = True

ACTION_SPACES = {
    "droid": ["joint_pos", "midtrain"],
    "kinova": ["joint_pos"],
    "bimanual_franka": ["joint_pos"],
    "google_robot": ["midtrain"],
    "widowx": ["midtrain"],
}
if args_cli.action_space is None:
    args_cli.action_space = ACTION_SPACES[args_cli.robot][0]
if args_cli.action_space not in ACTION_SPACES[args_cli.robot]:
    parser.error(f"--robot {args_cli.robot} does not support --action-space {args_cli.action_space}")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from policies.cosmos3.client import Cosmos3Client

if args_cli.robot == "kinova":
    from robolab.registrations.kinova.auto_env_registrations_jointpos import auto_register_kinova_envs
    from robolab.registrations.kinova.camera_presets import WRIST_LEFT_RIGHT

    auto_register_kinova_envs(task_dirs=args_cli.task_dirs, task=args_cli.task, cameras=WRIST_LEFT_RIGHT)
elif args_cli.robot == "bimanual_franka":
    from robolab.registrations.franka_bimanual.auto_env_registrations_jointpos import (
        auto_register_franka_bimanual_envs,
    )
    from robolab.registrations.franka_bimanual.camera_presets import BOTH_WRISTS_LEFT_RIGHT

    auto_register_franka_bimanual_envs(
        task_dirs=args_cli.task_dirs, task=args_cli.task, cameras=BOTH_WRISTS_LEFT_RIGHT
    )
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
elif args_cli.action_space == "midtrain":
    from robolab.registrations.droid.auto_env_registrations_abs_ik import auto_register_droid_abs_ik_envs
    from robolab.registrations.droid.camera_presets import WRIST_LEFT_RIGHT_HEAD

    auto_register_droid_abs_ik_envs(
        task_dirs=args_cli.task_dirs, task=args_cli.task, cameras=WRIST_LEFT_RIGHT_HEAD
    )
else:
    from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs
    from robolab.registrations.droid.camera_presets import WRIST_LEFT_RIGHT_HEAD

    auto_register_droid_envs(task=args_cli.task, cameras=WRIST_LEFT_RIGHT_HEAD)


def make_client(args: argparse.Namespace):
    """ """
    kwargs = dict(remote_host=args.remote_host, remote_port=args.remote_port, action_space=args.action_space)
    if args.robot == "google_robot":
        kwargs["left_camera_key"] = "head_cam"
    if args.robot == "droid" and args.action_space == "midtrain":
        # DroidIKActionCfg controls base_link, not eef_frame.
        from robolab.robots.droid import EEF_OFFSET_ROT

        kwargs["eef_rot_offset"] = EEF_OFFSET_ROT
    if args.robot == "bimanual_franka":
        from robolab.eval.bimanual_client import BimanualDualClient

        return BimanualDualClient(Cosmos3Client, **kwargs)
    return Cosmos3Client(**kwargs)


def main() -> None:
    """ """
    run_evaluation(args_cli, policy=POLICY, client_factory=make_client)
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\033[96m[RoboLab] Terminated with error: {e}\033[0m")
        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
