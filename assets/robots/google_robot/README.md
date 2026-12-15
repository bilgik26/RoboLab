# Google Robot (SimplerEnv Fractal / RT-1 embodiment)

This directory contains a self-contained, fixed-base USD asset for
SimplerEnv's Google Robot: a 7-DoF arm on a fixed mobile base, with a
2-finger parallel-jaw gripper and one head-mounted camera.

## Provenance

The robot description and geometry were derived from:

- [`simpler-env/ManiSkill2_real2sim`](https://github.com/simpler-env/ManiSkill2_real2sim)
  at commit `ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682`, specifically
  `mani_skill2_real2sim/assets/descriptions/googlerobot_description/google_robot_meta_sim_fix_wheel_fix_fingertip.urdf`.

The source repository is Apache-2.0 licensed. See `LICENSE-SIMPLERENV` in this
directory.

## Simulation configuration

The USD was converted with Isaac Sim 5.0 / Isaac Lab 2.2 via
`debug/scripts/convert_simplerenv_urdf.py`, which sanitizes three known
defects in the source URDF before handing it to `UrdfConverter` — see
`docs/available_robots.md` for the full diagnosis:

1. `inf`/`-inf` joint limit strings (unparseable) → replaced with a large
   finite bound.
2. `.`-containing link/joint names (invalid as USD prim names) → `.` → `_`.
3. **Mesh filenames whose basename isn't a valid USD prim name** — the actual
   root cause of the `RuntimeError: Used null prim` crash reported in an
   earlier investigation (`google_robot_meta_sim_fix_wheel_fix_fingertip.urdf`
   has 13 visual meshes named like `link_wheel.3obj.obj`, whose basename
   `link_wheel.3obj` is not a legal USD prim name) → sanitized to
   `[a-zA-Z0-9_]` only.

A fourth, separate defect was found and fixed in the conversion script
itself, not the URDF: `UrdfConverterCfg.usd_dir` **must be an absolute
path**. A relative path produces a valid-looking but broken top-level `.usd`
wrapper file (its sublayer paths get a spurious leading `/`, and USD silently
drops them) — a 492-byte stub, matching the original blocked attempt's
symptom exactly. This is likely what actually produced that stub, independent
of the mesh-filename issue above.

`merge_fixed_joints=True` (the converter default) collapsed every
geometry/inertia-less frame link — the TCP frame `link_gripper_tcp`, the
head camera mount `link_camera`, the mobile base's wheels, and all IMU /
time-of-flight / cliff-sensor mount frames (none of which RoboLab uses) —
into their nearest real parent body. The final articulation has 11 joints
(7 arm + 2 fingers + 2 head) and 12 bodies; see `robolab/robots/google_robot.py`
for how the TCP offset is recovered via a `body_offset` instead.

The actuator gains are simulation defaults, not measured from hardware —
this is a functional simulation model, not a calibrated digital twin. The
head camera's mount transform comes from the source URDF's own
`joint_camera_mount`; the optional synthetic wrist camera (see
`robolab/robots/google_robot.py`) does not exist on the real robot and its
orientation has not been verified by rendering a frame.

No pi0.5 or Cosmos3 checkpoint is trained on the Fractal action space or
observes this robot's single head camera in place of a wrist camera — see
`docs/available_robots.md` for what that means for policy evaluation on this
asset.
