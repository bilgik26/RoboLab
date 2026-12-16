# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bimanual Franka Panda (RoboMind dual-arm embodiment): two DROID Franka +
Robotiq 2F-85 arms composed into one PhysX articulation. See
assets/robots/franka_bimanual/README.md for how the USD is built.

The left arm (y = -0.45 m) keeps DROID's joint/body names; every DOF-bearing
joint and rigid body of the right arm (y = +0.45 m) has an "_r" suffix. Gains,
initial posture and cameras are DROID's (robolab/robots/droid.py), per arm.

NOTE: this file was rewritten in December 2026 after the original was lost to
a disk failure, from droid.py, the asset's composition scripts and the code
that uses it. It has not been run in simulation since.
"""

import os

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
import numpy as np
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import FrameTransformerCfg, OffsetCfg
from isaaclab.utils import configclass, noise

from robolab.constants import ROBOTS_DIR
from robolab.robots.droid import _WRIST_CAM as _DROID_WRIST_CAM
from robolab.robots.droid import (
    EEF_OFFSET_POS,
    EEF_OFFSET_ROT,
    BinaryJointPositionZeroToOneActionCfg,
    _to_torch,
)

# Per side: name suffix of joints/bodies, and the gripper base body's prim path.
JOINT_SUFFIX = {"left": "", "right": "_r"}
GRIPPER_BASE_PRIM = {
    "left": "{ENV_REGEX_NS}/robot/left/Gripper/Robotiq_2F_85/base_link",
    "right": "{ENV_REGEX_NS}/robot/right/Gripper/Robotiq_2F_85/base_link_r",
}
ARM_JOINT_NAMES = {
    side: [f"panda_joint{i}{suffix}" for i in range(1, 8)] for side, suffix in JOINT_SUFFIX.items()
}
GRIPPER_JOINT_NAME = {side: f"finger_joint{suffix}" for side, suffix in JOINT_SUFFIX.items()}

# Initial posture of each arm, as in DroidCfg.
_ARM_INIT = (0.0, -1 / 5 * np.pi, 0.0, -4 / 5 * np.pi, 0.0, 3 / 5 * np.pi, 0.0)

# Same camera and mount as DroidCfg.wrist_cam, one per arm.
_WRIST_CAM_LEFT = _DROID_WRIST_CAM.replace(prim_path=f"{GRIPPER_BASE_PRIM['left']}/wrist_cam_left")
_WRIST_CAM_RIGHT = _DROID_WRIST_CAM.replace(prim_path=f"{GRIPPER_BASE_PRIM['right']}/wrist_cam_right")


@configclass
class FrankaBimanualCfg:
    """Cfg class that adds robot articulation to scene configurations."""

    robot = ArticulationCfg(
        # Must be named "robot" (see assets/robots/franka_bimanual/README.md).
        prim_path="{ENV_REGEX_NS}/robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=os.path.join(ROBOTS_DIR, "franka_bimanual", "franka_bimanual.usd"),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=64,
                solver_velocity_iteration_count=0,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            # The articulation's root *body* is the left arm's panda_link0, and
            # reset_scene_to_default writes this pose to that body: y = -0.45
            # puts the arms at y = -0.45 and y = +0.45 after every reset.
            pos=(0.0, -0.45, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={
                **{
                    name: angle
                    for side in ("left", "right")
                    for name, angle in zip(ARM_JOINT_NAMES[side], _ARM_INIT)
                },
                # These patterns also match the right arm's "_r" joints.
                "finger_joint.*": 0.0,
                "right_outer.*": 0.0,
                "left_inner.*": 0.0,
                "right_inner.*": 0.0,
            },
        ),
        soft_joint_pos_limit_factor=1,
        actuators={
            "panda_shoulder": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[1-4]", "panda_joint[1-4]_r"],
                effort_limit=87.0,
                velocity_limit=2.175,
                stiffness=400.0,
                damping=80.0,
            ),
            "panda_forearm": ImplicitActuatorCfg(
                joint_names_expr=["panda_joint[5-7]", "panda_joint[5-7]_r"],
                effort_limit=12.0,
                velocity_limit=2.61,
                stiffness=400.0,
                damping=80.0,
            ),
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=["finger_joint", "finger_joint_r"],
                stiffness=None,
                damping=None,
                velocity_limit=5.0,
            ),
        },
    )

    wrist_cam_left = _WRIST_CAM_LEFT
    wrist_cam_right = _WRIST_CAM_RIGHT

    frames = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/robot/left/panda_link0",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path=GRIPPER_BASE_PRIM[side],
                name=f"{side}_eef_frame",
                offset=OffsetCfg(pos=EEF_OFFSET_POS, rot=EEF_OFFSET_ROT),
            )
            for side in ("left", "right")
        ],
    )


# Class-level label, assigned after the class body (see docs/robots.md).
# table_fixture is left at its default (FRANKA_TABLE_FIXTURE).
FrankaBimanualCfg.ee_recorder_bodies = {"left_ee_pose": "base_link", "right_ee_pose": "base_link_r"}


@configclass
class WristCameraLeftCfg:
    """Introspection wrapper for the left wrist camera (see FrankaBimanualCfg.wrist_cam_left)."""
    wrist_cam_left = _WRIST_CAM_LEFT


@configclass
class WristCameraRightCfg:
    """Introspection wrapper for the right wrist camera (see FrankaBimanualCfg.wrist_cam_right)."""
    wrist_cam_right = _WRIST_CAM_RIGHT

########################################################
# Contact gripper
########################################################

# One finger per hand: ContactSensor filtering needs exactly one prim per env
# (see contact_gripper in robolab/robots/droid.py).
contact_gripper = {
    "left": "{ENV_REGEX_NS}/robot/left/Gripper/Robotiq_2F_85/left_inner_finger",
    "right": "{ENV_REGEX_NS}/robot/right/Gripper/Robotiq_2F_85/left_inner_finger_r",
    "gripper": ["left", "right"],
}

########################################################
# Definitions
########################################################


def arm_joint_pos(env: ManagerBasedRLEnv, side: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    robot = env.scene[asset_cfg.name]
    joint_indices = [robot.data.joint_names.index(name) for name in ARM_JOINT_NAMES[side]]
    return _to_torch(robot.data.joint_pos)[:, joint_indices]


def gripper_pos(env: ManagerBasedRLEnv, side: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Returns gripper position as 0 for open and 1 for closed."""
    robot = env.scene[asset_cfg.name]
    joint_index = robot.data.joint_names.index(GRIPPER_JOINT_NAME[side])
    return _to_torch(robot.data.joint_pos)[:, [joint_index]] / (np.pi / 4)


########################################################
# Actions
########################################################


def _arm_action(side: str) -> mdp.JointPositionActionCfg:
    return mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=ARM_JOINT_NAMES[side],
        preserve_order=True,
        use_default_offset=False,
    )


def _gripper_action(side: str) -> BinaryJointPositionZeroToOneActionCfg:
    joint = GRIPPER_JOINT_NAME[side]
    return BinaryJointPositionZeroToOneActionCfg(
        asset_name="robot",
        joint_names=[joint],
        open_command_expr={joint: 0.0},
        close_command_expr={joint: np.pi / 4},
    )


@configclass
class FrankaBimanualJointPositionActionCfg:
    """16-dim joint-space action: [left arm (7), left gripper (1), right arm (7), right gripper (1)].

    The term order defines the action layout, which must match
    robolab/eval/bimanual_client.py.
    """

    left_arm = _arm_action("left")
    left_gripper = _gripper_action("left")
    right_arm = _arm_action("right")
    right_gripper = _gripper_action("right")


########################################################
# Observations
########################################################


@configclass
class FrankaBimanualProprioceptionObservationCfg(ObsGroup):
    """Per-arm proprioception; each side matches DROID's arm_joint_pos / gripper_pos."""

    left_arm_joint_pos = ObsTerm(func=arm_joint_pos, params={"side": "left"})
    left_gripper_pos = ObsTerm(
        func=gripper_pos, params={"side": "left"}, noise=noise.GaussianNoiseCfg(std=0.05), clip=(0, 1)
    )
    right_arm_joint_pos = ObsTerm(func=arm_joint_pos, params={"side": "right"})
    right_gripper_pos = ObsTerm(
        func=gripper_pos, params={"side": "right"}, noise=noise.GaussianNoiseCfg(std=0.05), clip=(0, 1)
    )

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = False
