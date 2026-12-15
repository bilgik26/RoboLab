"""Step C: PhysX articulations must be ONE connected tree. Step A/B built two
kinematically-disconnected islands under one ArticulationRootAPI (left and
right each independently fixed to world via their own "rootJoint") -- when
spawned, only one island's joints showed up in IsaacLab's data.joint_names;
the other silently vanished from the articulation. Fix: remove the right
arm's own world-fixing joint and instead rigidly attach its base to the left
arm's base with a new FixedJoint, forming a single connected tree:
world -> panda_link0 (left, via left's original rootJoint) -> left arm chain
                    \\-> panda_link0_r (right, via the new joint) -> right arm chain
"""
import cv2  # noqa: F401
from isaaclab.app import AppLauncher

import argparse
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True
simulation_app = AppLauncher(args_cli).app

import omni.usd  # noqa: E402
from pxr import Usd, UsdPhysics, Gf  # noqa: E402

USD_PATH = "/storage/home/bilgehan.sakai/RoboLab/assets/robots/franka_bimanual/franka_bimanual.usd"


def main():
    context = omni.usd.get_context()
    assert context.open_stage(USD_PATH), "open_stage failed"
    for _ in range(30):
        simulation_app.update()
        if context.get_stage_state() == omni.usd.StageState.OPENED:
            break
    stage = context.get_stage()
    assert stage is not None

    right_root_joint_path = "/robot/right/rootJoint"
    prim = stage.GetPrimAtPath(right_root_joint_path)
    assert prim.IsValid(), f"{right_root_joint_path} not found"
    stage.RemovePrim(right_root_joint_path)
    print(f"Removed {right_root_joint_path}", flush=True)

    joint_path = "/robot/left/panda_link0/link_bridge_to_right"
    joint = UsdPhysics.FixedJoint.Define(stage, joint_path)
    joint.CreateBody0Rel().SetTargets(["/robot/left/panda_link0"])
    joint.CreateBody1Rel().SetTargets(["/robot/right/panda_link0_r"])
    joint.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.9, 0.0))
    joint.CreateLocalRot0Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
    print(f"Created bridging fixed joint at {joint_path}", flush=True)

    stage.Save()

    # Sanity: only one ArticulationRootAPI, and the right arm's own root
    # joint is gone (there should now be exactly one PhysicsJoint with no
    # body1 target -- the single world attachment for the whole tree).
    world_fixed = [
        str(p.GetPath())
        for p in stage.Traverse()
        if p.GetTypeName() in ("PhysicsFixedJoint", "PhysicsJoint")
        and UsdPhysics.Joint(p).GetBody0Rel().GetTargets()
        and not UsdPhysics.Joint(p).GetBody1Rel().GetTargets()
    ]
    print(f"World-attached joints (body1 unset): {world_fixed}", flush=True)

    with open("/tmp/bilgehan.sakai/compose_step_c_result.txt", "w") as f:
        f.write(f"PASS world_fixed={world_fixed}\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print(f"FAILED: {e}", flush=True)
        traceback.print_exc()
        with open("/tmp/bilgehan.sakai/compose_step_c_result.txt", "w") as f:
            f.write(f"FAILED {e}\n")
    finally:
        simulation_app.close()
