# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SimplerEnv's WidowX (Bridge embodiment, Interbotix wx250s arm), converted
from the widowx_description URDF (simpler-env/ManiSkill2_real2sim,
Apache-2.0) via IsaacLab's UrdfConverter. See docs/available_robots.md for
the asset-conversion diagnosis and debug/scripts/convert_simplerenv_urdf.py
for the converter invocation.

No pi0.5/Cosmos3 checkpoint is trained on the Bridge action space, and this
robot has no onboard camera at all (Bridge data collection used external,
fixed cameras only) - see docs/available_robots.md for how the pi0.5 /
Cosmos3 clients handle the missing wrist_cam observation. Only an EE-pose
(differential IK) action space is provided; the arm has 6 DoF, not DROID's
7, which is why joint-position action reuse was never on the table here.

merge_fixed_joints collapsed every link between gripper_link and the URDF's
own TCP frame (ee_arm_link, gripper_prop_link, gripper_bar_link,
fingers_link, ee_gripper_link) into gripper_link, despite most of them
carrying a small nonzero mass: the importer's merge criterion is collision
geometry, not mass/inertia, and none of these links have a <collision> tag.
GRIPPER_TCP_OFFSET_POS is the sum of the (zero-rotation, x-axis-only) fixed
joint translations from gripper_link to ee_gripper_link in the source URDF
(0.043 + 0 + 0.023 + 0.027575 m), applied as a body_offset instead.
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

GRIPPER_TCP_OFFSET_POS: tuple[float, float, float] = (0.093575, 0.0, 0.0)

# Optional synthetic wrist camera. Bridge/WidowX data collection used only
# external fixed cameras (see module docstring) - this is a RoboLab-added
# sensor for evaluations that opt into a wrist_cam observation instead of
# the masked-image fallback in the pi0.5/Cosmos3 clients. Mounted on
# gripper_link, pointed along the gripper's approach axis (+X in
# gripper_link's own frame, per the URDF).
_WRIST_CAM = TiledCameraCfg(
    prim_path="{ENV_REGEX_NS}/robot/gripper_link/wrist_cam",
    height=720,
    width=1280,
    data_types=["rgb"],
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=2.8,
        focus_distance=28.0,
        horizontal_aperture=5.376,
        vertical_aperture=3.024,
    ),
    # Orientation is a best-effort estimate (points the camera's forward axis
    # along gripper_link's approach axis), not yet verified by rendering a
    # frame - see docs/available_robots.md.
    offset=TiledCameraCfg.OffsetCfg(
        pos=(0.06, 0.0, 0.0), rot=(0.5, 0.5, -0.5, -0.5), convention="world"
    ),
)

ARM_JOINT_NAMES = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
# left_finger/right_finger are prismatic, range [0.015, 0.037] m; larger = more open.
GRIPPER_JOINT_COMMANDS = {"left_finger": 0.015, "right_finger": 0.015}
GRIPPER_OPEN_COMMANDS = {"left_finger": 0.037, "right_finger": 0.037}
END_EFFECTOR_LINK_NAME = "gripper_link"

# Per-joint PD gains from SimplerEnv's active WidowX controller
# (arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos in
# ManiSkill2_real2sim/mani_skill2_real2sim/agents/configs/widowx/defaults.py).
ARM_STIFFNESS = {
    "waist": 1169.7891719504198,
    "shoulder": 730.0,
    "elbow": 808.4601346394447,
    "forearm_roll": 1229.1299089624076,
    "wrist_angle": 1272.2760456418862,
    "wrist_rotate": 1056.3326605132252,
}
ARM_DAMPING = {
    "waist": 330.0,
    "shoulder": 180.0,
    "elbow": 152.12036565582588,
    "forearm_roll": 309.6215302722146,
    "wrist_angle": 201.04998711007383,
    "wrist_rotate": 269.51458932695414,
}
ARM_EFFORT_LIMIT = {
    "waist": 200.0,
    "shoulder": 200.0,
    "elbow": 100.0,
    "forearm_roll": 100.0,
    "wrist_angle": 100.0,
    "wrist_rotate": 100.0,
}


@configclass
class WidowXCfg:
    """Cfg class that adds robot articulation to scene configurations.

    The real WidowX/Bridge setup has no onboard camera (see module
    docstring); wrist_cam here is a RoboLab-added synthetic sensor, opt-in
    via camera_presets (see robolab/registrations/widowx/camera_presets.py).
    """

    robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=os.path.join(ROBOTS_DIR, "widowx", "widowx.usd"),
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
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
            joint_pos={
                "waist": 0.0,
                "shoulder": 0.0,
                "elbow": 0.0,
                "forearm_roll": 0.0,
                "wrist_angle": 0.0,
                "wrist_rotate": 0.0,
                "left_finger": 0.037,
                "right_finger": 0.037,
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
                stiffness=1000.0,
                damping=200.0,
            ),
        },
    )

    wrist_cam = _WRIST_CAM

    frames = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/robot/base_link",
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
# WidowX is table-mounted in Bridge's setup; leave table_fixture at its
# default (FRANKA_TABLE_FIXTURE), matching robolab/robots/kinova_gen3.py.
WidowXCfg.ee_recorder_bodies = {"ee_pose": END_EFFECTOR_LINK_NAME}


@configclass
class WristCameraCfg:
    """Introspection wrapper for the optional synthetic wrist camera (see _WRIST_CAM above)."""
    wrist_cam = _WRIST_CAM

########################################################
# Contact gripper
########################################################

contact_gripper = {
    "left": "{ENV_REGEX_NS}/robot/left_finger_link",
    "right": "{ENV_REGEX_NS}/robot/right_finger_link",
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
    # left_finger/right_finger range [0.015, 0.037]; 0.037 = open, 0.015 = closed.
    return (0.037 - joint_pos) / (0.037 - 0.015)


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
class WidowXIKActionCfg:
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
class WidowXRelIKActionCfg:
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
