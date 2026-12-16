# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# isort: skip_file

"""Measure how far a floor-standing robot's lowest colliders reach below its root.

The result is the value for the robot cfg's ``root_z_above_ground`` label (see
docs/robots.md): with it, the robot stands exactly on the scene's ground plane.
The USD is measured as authored, i.e. with all joints at zero.

Usage (run inside the RoboLab venv):
    OMNI_KIT_ACCEPT_EULA=Y ./.venv/bin/python debug/scripts/check_standing_contact.py \
        --usd assets/robots/google_robot/google_robot.usd --root-link link_base
"""

import argparse


def lowest_colliders(usd_path: str, root_link: str | None) -> list[tuple[float, str]]:
    """Return (z relative to the robot root, prim path) of every collider, lowest first."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    prims = list(Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies()))
    root = stage.GetDefaultPrim()
    if root_link is not None:
        root = next(prim for prim in prims if prim.GetName() == root_link)
    world_to_root = UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()

    # Collision meshes are often authored with purpose "guide".
    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide]
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes)
    meters = UsdGeom.GetStageMetersPerUnit(stage)
    result = []
    for prim in prims:
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        bbox = cache.ComputeWorldBound(prim)
        bbox.Transform(Gf.Matrix4d(world_to_root))
        result.append((bbox.ComputeAlignedRange().GetMin()[2] * meters, str(prim.GetPath())))
    return sorted(result)


def main() -> None:
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--usd", type=str, required=True, help="Path to the robot USD.")
    parser.add_argument("--root-link", type=str, default=None, help="Root body name (default: the USD's default prim).")
    AppLauncher.add_app_launcher_args(parser)
    args_cli, _ = parser.parse_known_args()
    args_cli.headless = True
    simulation_app = AppLauncher(args_cli).app  # makes pxr importable

    colliders = lowest_colliders(args_cli.usd, args_cli.root_link)
    for z, path in colliders[:10]:
        print(f"{z:+.6f} m  {path}")
    print(f"root_z_above_ground = {-colliders[0][0]:.6f}")
    simulation_app.close()


if __name__ == "__main__":
    main()
