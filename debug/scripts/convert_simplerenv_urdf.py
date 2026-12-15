# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Convert a SimplerEnv (ManiSkill2_real2sim) URDF asset to USD for RoboLab.

IsaacLab's UrdfConverter builds USD prim names directly from mesh filenames
(minus the final extension). A prim name outside ``[a-zA-Z_][a-zA-Z0-9_]*``
(e.g. ``link_wheel.3obj.obj`` or ``WXSA-250-M-1-Base.obj``) produces an
ill-formed SdfPath during import; USD prim creation then fails silently and
the *next* command that references the missing prim raises
``RuntimeError: Used null prim``. See docs/available_robots.md for the full
diagnosis. This script sanitizes mesh filenames (and the two other known
SimplerEnv URDF defects: ``inf``/``-inf`` joint limits and ``.``-containing
link/joint names) before handing the URDF to UrdfConverter.

Usage (run inside the RoboLab venv, with a GPU available):
    OMNI_KIT_ACCEPT_EULA=Y ./.venv/bin/python debug/scripts/convert_simplerenv_urdf.py \
        --urdf /path/to/source.urdf \
        --out-dir assets/robots/<name> \
        --usd-file-name <name>.usd
"""

import argparse
import os
import re
import shutil
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--urdf", type=str, required=True, help="Path to the source URDF file.")
parser.add_argument("--out-dir", type=str, required=True, help="Output directory for the generated USD.")
parser.add_argument("--usd-file-name", type=str, required=True)
parser.add_argument("--work-dir", type=str, default=None, help="Scratch dir for the sanitized URDF copy.")
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg  # noqa: E402

VALID_NAME = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def sanitize_urdf(src_urdf: str, work_dir: str) -> str:
    """Copy the URDF's directory tree into ``work_dir`` and fix known defects."""
    src_dir = os.path.dirname(os.path.abspath(src_urdf))
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir)
    shutil.copytree(src_dir, work_dir)
    dst_urdf = os.path.join(work_dir, os.path.basename(src_urdf))

    text = open(dst_urdf).read()

    # 1. inf/-inf joint limits: the importer's float parser rejects the literal strings.
    text = text.replace('upper="inf"', 'upper="1e6"').replace('lower="-inf"', 'lower="-1e6"')

    # 2. "." in link/joint names: invalid in USD prim names.
    def fix_name_dots(m: re.Match) -> str:
        return m.group(0).replace(".", "_")

    text = re.sub(r'(link|joint) name="[^"]*\.[^"]*"', fix_name_dots, text)
    text = re.sub(r'(parent|child) link="[^"]*\.[^"]*"', fix_name_dots, text)

    # 3. Mesh filenames whose basename isn't a valid USD prim name (root cause
    #    of the "Used null prim" crash - see module docstring).
    def fix_mesh(m: re.Match) -> str:
        fn = m.group(1)
        d, base = os.path.split(fn)
        name, ext = os.path.splitext(base)
        if VALID_NAME.match(name):
            return m.group(0)
        new_name = re.sub(r"[^a-zA-Z0-9_]", "_", name)
        if new_name[0].isdigit():
            new_name = "_" + new_name
        new_fn = os.path.join(d, new_name + ext) if d else new_name + ext
        old_path = os.path.join(work_dir, fn)
        new_path = os.path.join(work_dir, new_fn)
        if os.path.exists(old_path) and not os.path.exists(new_path):
            shutil.copy(old_path, new_path)
        return f'filename="{new_fn}"'

    text = re.sub(r'filename="([^"]*)"', fix_mesh, text)
    open(dst_urdf, "w").write(text)
    return dst_urdf


def main():
    work_dir = args_cli.work_dir or os.path.join(os.path.dirname(args_cli.urdf), "_sanitized")
    sanitized_urdf = sanitize_urdf(args_cli.urdf, work_dir)
    print(f"[convert_simplerenv_urdf] Sanitized URDF at {sanitized_urdf}")

    cfg = UrdfConverterCfg(
        asset_path=sanitized_urdf,
        usd_dir=args_cli.out_dir,
        usd_file_name=args_cli.usd_file_name,
        fix_base=True,
        merge_fixed_joints=True,
        force_usd_conversion=True,
        make_instanceable=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=100.0, damping=1.0)
        ),
    )
    converter = UrdfConverter(cfg)
    print(f"[convert_simplerenv_urdf] SUCCESS: usd at {converter.usd_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        simulation_app.close()
        sys.exit(1)
    simulation_app.close()
