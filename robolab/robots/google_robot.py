# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SimplerEnv's Google Robot (Fractal / RT-1 embodiment), converted from the
googlerobot_description URDF (simpler-env/ManiSkill2_real2sim, Apache-2.0)
via IsaacLab's UrdfConverter. See assets/robots/google_robot/README.md for
provenance and debug/scripts/convert_simplerenv_urdf.py for the converter
invocation.

A 7-DoF arm on a fixed mobile base, with a 2-finger gripper and a pan/tilt
head carrying the robot's only camera. No pi0.5/Cosmos3 checkpoint is trained
on the Fractal action space, so only EE-pose (differential IK) action spaces
are provided.

merge_fixed_joints collapsed the TCP frame (link_gripper_tcp) into
link_gripper and the camera mount (link_camera) into link_head_tilt; both
poses are recovered below from the source URDF's fixed joints
(gripper_tcp_joint, joint_camera_mount).

NOTE: this file was rewritten in December 2026 after the original was lost to
a disk failure. Every numeric value in the configs below is the original's, as
recorded in output/2026-08-27_00-20-21_pi05/BananaInBowlTaskGoogleRobotIK/env_cfg.json;
the comments and function bodies are new. It has not been run in simulation
since.
"""

import os

import isaaclab.sim as sim_utils
import torch
import warp as wp
from isaaclab.assets import ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import TiledCameraCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import FrameTransformerCfg, OffsetCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import subtract_frame_transforms

from robolab.constants import ROBOTS_DIR
from robolab.robots.droid import BinaryJointPositionZeroToOneActionCfg

# link_gripper -> link_gripper_tcp translation (URDF gripper_tcp_joint). Its
# rotation is under 0.3 degrees and is ignored.
GRIPPER_TCP_OFFSET_POS: tuple[float, float, float] = (0.0043374896, 0.0018852949, 0.16353297)

ARM_JOINT_NAMES = [
    "joint_torso",
    "joint_shoulder",
    "joint_bicep",
    "joint_elbow",
    "joint_forearm",
    "joint_wrist",
    "joint_gripper",  # wrist roll, despite the name; the fingers are joint_finger_*
]
HEAD_JOINT_NAMES = ["joint_head_pan", "joint_head_tilt"]
# Both fingers are revolute: 0 = open, 1.3 rad (URDF upper limit) = closed.
GRIPPER_CLOSED_POS = 1.3
GRIPPER_JOINT_COMMANDS = {"joint_finger_left": GRIPPER_CLOSED_POS, "joint_finger_right": GRIPPER_CLOSED_POS}
GRIPPER_OPEN_COMMANDS = {"joint_finger_left": 0.0, "joint_finger_right": 0.0}
END_EFFECTOR_LINK_NAME = "link_gripper"

# Per-joint PD gains from SimplerEnv's GoogleRobotDefaultConfig
# (ManiSkill2_real2sim/mani_skill2_real2sim/agents/configs/google_robot/defaults.py).
ARM_STIFFNESS = {
    "joint_torso": 1700.0,
    "joint_shoulder": 1737.0471680861954,
    "joint_bicep": 979.975871856535,
    "joint_elbow": 930.0,
    "joint_forearm": 1212.154500274304,
    "joint_wrist": 432.96500923932535,
    "joint_gripper": 468.0013365498738,
}
ARM_DAMPING = {
    "joint_torso": 1059.9791902443303,
    "joint_shoulder": 1010.4720585373592,
    "joint_bicep": 767.2803161582076,
    "joint_elbow": 680.0,
    "joint_forearm": 674.9946964336588,
    "joint_wrist": 274.613381336198,
    "joint_gripper": 340.532560578637,
}
ARM_EFFORT_LIMIT = {
    "joint_torso": 300.0,
    "joint_shoulder": 300.0,
    "joint_bicep": 100.0,
    "joint_elbow": 100.0,
    "joint_forearm": 100.0,
    "joint_wrist": 100.0,
    "joint_gripper": 100.0,
}

# The robot's real head camera, at the URDF's joint_camera_mount. Resolution and
# intrinsics follow SimplerEnv's overhead_camera (fx = fy = 425 px at 640x512).
#
# NOTE: rot is joint_camera_mount's optical-frame rotation, but convention is
# "world" (+X forward), under which this quaternion looks along link_head_tilt's
# -Y. For the optical frame, convention="ros" would look along +X. Kept as
# recorded; check a rendered frame before relying on this view.
_HEAD_CAM = TiledCameraCfg(
    prim_path="{ENV_REGEX_NS}/robot/link_head_tilt/head_cam",
    height=512,
    width=640,
    data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=3.57,
        focus_distance=28.0,
        horizontal_aperture=5.376,
        vertical_aperture=4.3008,
    ),
    offset=TiledCameraCfg.OffsetCfg(pos=(0.10488, 0.0, 0.0), rot=(0.5, -0.5, 0.5, -0.5), convention="world"),
)

# Optional synthetic wrist camera, not present on the real robot - for
# evaluations that opt into a wrist_cam observation instead of the
# masked-image fallback in the pi0.5/Cosmos3 clients. Best-effort pose, not
# verified by rendering a frame (see the convention note on _HEAD_CAM).
_WRIST_CAM = TiledCameraCfg(
    prim_path="{ENV_REGEX_NS}/robot/link_gripper/wrist_cam",
    height=720,
    width=1280,
    data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=2.8,
        focus_distance=28.0,
        horizontal_aperture=5.376,
        vertical_aperture=3.024,
    ),
    offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.12), rot=(0.5, -0.5, 0.5, -0.5), convention="world"),
)


@configclass
class GoogleRobotCfg:
    """Cfg class that adds robot articulation to scene configurations.

    wrist_cam is a RoboLab-added synthetic sensor, observed only when opted
    into via camera_presets (see robolab/registrations/google_robot/camera_presets.py).
    """

    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=os.path.join(ROBOTS_DIR, "google_robot", "google_robot.usd"),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True, max_depenetration_velocity=5.0
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=64,
                solver_velocity_iteration_count=4,
                fix_root_link=True,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            # Set back from the table, which starts at x = 0.197 m. z is replaced
            # per scene through root_z_above_ground below.
            pos=(-0.5, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={
                **{name: 0.0 for name in ARM_JOINT_NAMES},
                **GRIPPER_OPEN_COMMANDS,
                **{name: 0.0 for name in HEAD_JOINT_NAMES},
            },
        ),
        soft_joint_pos_limit_factor=1.0,
        actuators={
            # Per-joint gains matched to SimplerEnv (see ARM_STIFFNESS/ARM_DAMPING/
            # ARM_EFFORT_LIMIT above).
            "arm": ImplicitActuatorCfg(
                joint_names_expr=ARM_JOINT_NAMES,
                effort_limit=ARM_EFFORT_LIMIT,
                velocity_limit=1.5,
                stiffness=ARM_STIFFNESS,
                damping=ARM_DAMPING,
            ),
            # SimplerEnv gripper_stiffness/gripper_damping/gripper_force_limit.
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=list(GRIPPER_JOINT_COMMANDS),
                effort_limit=60.0,
                velocity_limit=1.0,
                stiffness=200.0,
                damping=8.0,
            ),
            # Not part of any action space: holds the head at its initial pose.
            "head": ImplicitActuatorCfg(
                joint_names_expr=HEAD_JOINT_NAMES,
                effort_limit=10.0,
                velocity_limit=2.0,
                stiffness=2000.0,
                damping=900.0,
            ),
        },
    )

    head_cam = _HEAD_CAM
    wrist_cam = _WRIST_CAM

    frames = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/robot/link_base",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path=f"{{ENV_REGEX_NS}}/robot/{END_EFFECTOR_LINK_NAME}",
                name="eef_frame",
                offset=OffsetCfg(pos=GRIPPER_TCP_OFFSET_POS),
            ),
        ],
    )


# Class-level labels, assigned after the class body (see docs/robots.md).
# The mobile base stands on the floor: no table fixture.
GoogleRobotCfg.table_fixture = None
# Reach of the lowest colliders (the rear wheels) below the root, from the
# source URDF's collision meshes.
GoogleRobotCfg.root_z_above_ground = 0.067396
GoogleRobotCfg.ee_recorder_bodies = {"ee_pose": END_EFFECTOR_LINK_NAME}


@configclass
class HeadCameraCfg:
    """Introspection wrapper for the head camera (see _HEAD_CAM above)."""
    head_cam = _HEAD_CAM


@configclass
class WristCameraCfg:
    """Introspection wrapper for the optional synthetic wrist camera (see _WRIST_CAM above)."""
    wrist_cam = _WRIST_CAM

########################################################
# Contact gripper
########################################################

contact_gripper = {
    "left": "{ENV_REGEX_NS}/robot/link_finger_left",
    "right": "{ENV_REGEX_NS}/robot/link_finger_right",
    "gripper": ["left", "right"],
}

########################################################
# Definitions
########################################################


def _to_torch(value):
    """Return robot/frame data as a torch tensor regardless of backend."""
    if isinstance(value, torch.Tensor):
        return value
    return wp.to_torch(value)


def arm_joint_pos(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    robot = env.scene[asset_cfg.name]
    joint_indices = [
        i for i, name in enumerate(robot.data.joint_names) if name in ARM_JOINT_NAMES
    ]
    return _to_torch(robot.data.joint_pos)[:, joint_indices]


def gripper_pos(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Returns gripper position as 0 for open and 1 for closed."""
    robot = env.scene[asset_cfg.name]
    joint_indices = [
        i for i, name in enumerate(robot.data.joint_names) if name in GRIPPER_JOINT_COMMANDS
    ]
    joint_pos = _to_torch(robot.data.joint_pos)[:, joint_indices].mean(dim=-1, keepdim=True)
    return joint_pos / GRIPPER_CLOSED_POS


def eef_pos(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("frames")):
    """Returns the eef_frame position (x, y, z) in the robot-root frame (see docs/frames.md)."""
    frames = env.scene[asset_cfg.name]
    robot = env.scene["robot"]
    idx = frames.data.target_frame_names.index("eef_frame")
    pos, _ = subtract_frame_transforms(
        _to_torch(robot.data.root_pos_w),
        _to_torch(robot.data.root_quat_w),
        _to_torch(frames.data.target_pos_w)[:, idx, :],
    )
    return pos


def eef_quat(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("frames")):
    """Returns the eef_frame orientation as quaternion (w, x, y, z) in the robot-root frame."""
    frames = env.scene[asset_cfg.name]
    robot = env.scene["robot"]
    idx = frames.data.target_frame_names.index("eef_frame")
    _, quat = subtract_frame_transforms(
        _to_torch(robot.data.root_pos_w),
        _to_torch(robot.data.root_quat_w),
        q02=_to_torch(frames.data.target_quat_w)[:, idx, :],
    )
    return quat


########################################################
# Actions
########################################################


@configclass
class GoogleRobotIKActionCfg:
    """Absolute end-effector pose control via differential IK.

    Cartesian targets are in the robot-root frame (see docs/frames.md). See
    DroidIKActionCfg in robolab/robots/droid.py for why body_offset.rot is
    deliberately left unset.
    """

    arm_action = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=ARM_JOINT_NAMES,
        body_name=END_EFFECTOR_LINK_NAME,
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
        scale=1.0,
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=GRIPPER_TCP_OFFSET_POS),
    )

    gripper_action = BinaryJointPositionZeroToOneActionCfg(
        asset_name="robot",
        joint_names=list(GRIPPER_JOINT_COMMANDS),
        open_command_expr=GRIPPER_OPEN_COMMANDS,
        close_command_expr=GRIPPER_JOINT_COMMANDS,
    )


@configclass
class GoogleRobotRelIKActionCfg:
    """Relative end-effector pose control via differential IK.

    Cartesian deltas are on robot-root axes (see docs/frames.md).
    """

    arm_action = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=ARM_JOINT_NAMES,
        body_name=END_EFFECTOR_LINK_NAME,
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
        scale=0.5,
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=GRIPPER_TCP_OFFSET_POS),
    )

    gripper_action = BinaryJointPositionZeroToOneActionCfg(
        asset_name="robot",
        joint_names=list(GRIPPER_JOINT_COMMANDS),
        open_command_expr=GRIPPER_OPEN_COMMANDS,
        close_command_expr=GRIPPER_JOINT_COMMANDS,
    )


########################################################
# Observations
########################################################


@configclass
class ProprioceptionObservationCfg(ObsGroup):
    arm_joint_pos = ObsTerm(func=arm_joint_pos)
    gripper_pos = ObsTerm(func=gripper_pos, clip=(0, 1))
    eef_pos = ObsTerm(func=eef_pos)
    eef_quat = ObsTerm(func=eef_quat)

    def __post_init__(self) -> None:
        self.enable_corruption = False
        self.concatenate_terms = False
