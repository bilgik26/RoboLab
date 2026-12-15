"""Compose a single combined bimanual-Franka USD from two references to the
existing DROID Franka+Robotiq asset, per docs/robots.md's documented pattern
(one ArticulationCfg named "robot", both arms as sub-trees of it).

Step A: build the referenced (not yet renamed) stage and save it.
Step B (separate script): rename the right arm's joint/body prims to avoid
name collisions in IsaacLab's flattened joint_names/body_names arrays.
"""
import cv2  # noqa: F401
from isaaclab.app import AppLauncher

import argparse
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True
simulation_app = AppLauncher(args_cli).app

from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

SRC = "/storage/home/bilgehan.sakai/RoboLab/assets/robots/franka_robotiq_2f_85_flattened.usd"
OUT = "/storage/home/bilgehan.sakai/RoboLab/assets/robots/franka_bimanual/franka_bimanual.usd"

import os  # noqa: E402
os.makedirs(os.path.dirname(OUT), exist_ok=True)

stage = Usd.Stage.CreateNew(OUT)

root = UsdGeom.Xform.Define(stage, "/robot")
stage.SetDefaultPrim(root.GetPrim())

left = UsdGeom.Xform.Define(stage, "/robot/left")
left.AddTranslateOp().Set((0.0, -0.45, 0.0))
left.GetPrim().GetReferences().AddReference(assetPath=SRC, primPath="/panda")

right = UsdGeom.Xform.Define(stage, "/robot/right")
right.AddTranslateOp().Set((0.0, 0.45, 0.0))
right.GetPrim().GetReferences().AddReference(assetPath=SRC, primPath="/panda")

stage.Save()

# Remove the ArticulationRootAPI each side inherits from the referenced /panda
# prim (composed-in from a weaker layer), so there is exactly one, on /robot.
for wrapper in (left, right):
    prim = wrapper.GetPrim()
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        print(f"Removed ArticulationRootAPI from {prim.GetPath()}", flush=True)

if not root.GetPrim().HasAPI(UsdPhysics.ArticulationRootAPI):
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    print(f"Applied ArticulationRootAPI to {root.GetPrim().GetPath()}", flush=True)

stage.Save()

# Verify: exactly one ArticulationRootAPI in the whole stage.
roots = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
print(f"ArticulationRootAPI prims: {roots}", flush=True)
assert roots == ["/robot"], f"Expected exactly ['/robot'], got {roots}"

# Flatten: bake the two referenced copies into concrete local prim specs.
# Step B (renaming the right arm's joints/bodies) needs this -- USD refuses
# to rename an "ancestral" prim (one whose spec comes from a reference arc);
# it can only rename prims defined locally in the current layer.
flattened_layer = stage.Flatten()
flattened_layer.Export(OUT)
print(f"Flattened and re-saved: {OUT}", flush=True)

print(f"Saved: {OUT}", flush=True)
with open("/tmp/bilgehan.sakai/compose_step_a_result.txt", "w") as f:
    f.write(f"PASS roots={roots}\n")

simulation_app.close()
