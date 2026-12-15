# WidowX (SimplerEnv Bridge embodiment, Interbotix wx250s)

This directory contains a self-contained, fixed-base USD asset for
SimplerEnv's WidowX: an Interbotix wx250s 6-DoF arm with a 2-finger
parallel-jaw gripper. No onboard camera — Bridge data collection used only
external, fixed cameras.

## Provenance

The robot description and geometry were derived from:

- [`simpler-env/ManiSkill2_real2sim`](https://github.com/simpler-env/ManiSkill2_real2sim)
  at commit `ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682`, specifically
  `mani_skill2_real2sim/assets/descriptions/widowx_description/wx250s.urdf`.

The source repository is Apache-2.0 licensed. See `LICENSE-SIMPLERENV` in this
directory.

## Simulation configuration

The USD was converted with Isaac Sim 5.0 / Isaac Lab 2.2 via
`debug/scripts/convert_simplerenv_urdf.py` — see
`assets/robots/google_robot/README.md` and `docs/available_robots.md` for the
full diagnosis of the conversion pitfalls this script works around
(mesh-filename-derived USD prim names must be valid identifiers; `usd_dir`
must be an absolute path). Unlike Google Robot's URDF, this one had none of
the `inf`-limit or `.`-in-name defects; only the mesh-filename check applied,
and even that found nothing to fix — this URDF's failure mode was instead a
mesh *basename* containing `-` (e.g. `WXSA-250-M-1-Base.obj`), also an
invalid USD prim name character, confirming the fix generalizes beyond `.`.

`merge_fixed_joints=True` (the converter default) collapsed every link
between `gripper_link` and the URDF's own TCP frame (`ee_arm_link`,
`gripper_prop_link`, `gripper_bar_link`, `fingers_link`, `ee_gripper_link`)
into `gripper_link`, despite most of them carrying a small nonzero mass: the
importer's merge criterion is collision geometry, not mass/inertia, and none
of these links have a `<collision>` tag. The final articulation has 8 joints
(6 arm + 2 fingers) and 9 bodies; see `robolab/robots/widowx.py` for how the
TCP offset is recovered via a `body_offset` instead.

The actuator gains are simulation defaults, not measured from hardware —
this is a functional simulation model, not a calibrated digital twin. The
optional synthetic wrist camera (see `robolab/robots/widowx.py`) does not
exist on the real robot/setup and its orientation has not been verified by
rendering a frame.

No pi0.5 or Cosmos3 checkpoint is trained on the Bridge action space, and
this robot has no camera contract to reuse at all (the real setup uses only
external cameras) — see `docs/available_robots.md` for what that means for
policy evaluation on this asset.
