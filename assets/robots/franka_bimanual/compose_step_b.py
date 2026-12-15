"""Step B: rename the right arm's joint/body prims (append "_r") so
IsaacLab's flattened joint_names/body_names arrays have no collisions with
the left arm, which keeps its original names.
"""
import cv2  # noqa: F401
from isaaclab.app import AppLauncher

import argparse
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True
simulation_app = AppLauncher(args_cli).app

import omni.kit.commands  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Usd, UsdPhysics  # noqa: E402

USD_PATH = "/storage/home/bilgehan.sakai/RoboLab/assets/robots/franka_bimanual/franka_bimanual.usd"

BODIES = [
    "panda_link0", "panda_link1", "panda_link2", "panda_link3", "panda_link4",
    "panda_link5", "panda_link6", "panda_link7", "panda_link8",
    "Gripper/Robotiq_2F_85/base_link",
    "Gripper/Robotiq_2F_85/left_outer_knuckle",
    "Gripper/Robotiq_2F_85/left_outer_finger",
    "Gripper/Robotiq_2F_85/left_inner_finger",
    "Gripper/Robotiq_2F_85/left_inner_knuckle",
    "Gripper/Robotiq_2F_85/right_outer_knuckle",
    "Gripper/Robotiq_2F_85/right_outer_finger",
    "Gripper/Robotiq_2F_85/right_inner_finger",
    "Gripper/Robotiq_2F_85/right_inner_knuckle",
]

JOINTS = [
    "panda_link0/panda_joint1", "panda_link1/panda_joint2", "panda_link2/panda_joint3",
    "panda_link3/panda_joint4", "panda_link4/panda_joint5", "panda_link5/panda_joint6",
    "panda_link6/panda_joint7",
    "Gripper/Robotiq_2F_85/Joints/finger_joint",
    "Gripper/Robotiq_2F_85/Joints/right_outer_knuckle_joint",
    "Gripper/Robotiq_2F_85/Joints/right_inner_finger_joint",
    "Gripper/Robotiq_2F_85/Joints/right_inner_finger_knuckle_joint",
    "Gripper/Robotiq_2F_85/Joints/left_inner_finger_knuckle_joint",
    "Gripper/Robotiq_2F_85/Joints/left_inner_finger_joint",
]

RIGHT_PREFIX = "/robot/right/"


def main():
    context = omni.usd.get_context()
    result = context.open_stage(USD_PATH)
    assert result, "open_stage failed"
    for _ in range(30):
        simulation_app.update()
        if context.get_stage_state() == omni.usd.StageState.OPENED:
            break
    stage = context.get_stage()
    assert stage is not None, "stage failed to load into context"

    rel_paths = BODIES + JOINTS
    abs_paths = [RIGHT_PREFIX + p for p in rel_paths]
    # Deepest-first: a child must be moved before its ancestor is renamed,
    # otherwise the child's precomputed old path goes stale.
    abs_paths.sort(key=lambda p: p.count("/"), reverse=True)

    for old_path in abs_paths:
        parent, name = old_path.rsplit("/", 1)
        new_path = f"{parent}/{name}_r"
        prim = stage.GetPrimAtPath(old_path)
        if not prim.IsValid():
            print(f"SKIP (not found): {old_path}", flush=True)
            continue
        ok = omni.kit.commands.execute("MovePrim", path_from=old_path, path_to=new_path)
        print(f"rename {old_path} -> {new_path}: {ok}", flush=True)

    stage.Save()

    # Verify: no duplicate names among RigidBody prims or DOF-bearing (revolute/
    # prismatic) joint prims -- these are what IsaacLab tracks in
    # data.body_names / data.joint_names. Fixed joints (0 DOF: rootJoint,
    # panda_hand_joint, panda_joint8, the gripper FixedJoints) are excluded on
    # purpose -- they carry no DOF and IsaacLab does not track them by name.
    from pxr import UsdPhysics as _UP

    names = []
    for prim in stage.Traverse():
        is_dof_joint = prim.GetTypeName() in ("PhysicsRevoluteJoint", "PhysicsPrismaticJoint")
        is_body = prim.HasAPI(_UP.RigidBodyAPI)
        if is_dof_joint or is_body:
            names.append(prim.GetName())

    dupes = {n for n in names if names.count(n) > 1}
    print(f"Total DOF-joint/body prims: {len(names)}; duplicate names: {dupes}", flush=True)

    with open("/tmp/bilgehan.sakai/compose_step_b_result.txt", "w") as f:
        if dupes:
            f.write(f"FAILED duplicates={dupes}\n")
        else:
            f.write(f"PASS total={len(names)}\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print(f"FAILED: {e}", flush=True)
        traceback.print_exc()
        with open("/tmp/bilgehan.sakai/compose_step_b_result.txt", "w") as f:
            f.write(f"FAILED {e}\n")
    finally:
        simulation_app.close()
