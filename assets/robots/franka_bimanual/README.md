# Bimanual Franka Panda

This directory contains a single, self-contained USD asset for a bimanual
Franka Panda cell: two Franka + Robotiq 2F-85 arms as **one** PhysX
Articulation, per `docs/robots.md`'s documented robot pattern (a robot is one
`ArticulationCfg` field named `robot`; the bimanual `contact_gripper` example
in that doc puts both hands under a single `{ENV_REGEX_NS}/robot/...`).

## Provenance

No new geometry was authored. `franka_bimanual.usd` was composed entirely
from two references to RoboLab's existing DROID asset
(`../franka_robotiq_2f_85_flattened.usd`), which already carries its own
license terms (see that file's own provenance / RoboLab's top-level LICENSE).

## Structure

- `/robot` — the shared `ArticulationRootAPI` prim (default prim).
- `/robot/left` — reference to the DROID asset's `/panda` prim, translated
  `(0, -0.45, 0)`. Keeps every original joint/body/camera name unchanged
  (`panda_joint1`..`panda_joint7`, `finger_joint`, `base_link`, ...).
- `/robot/right` — same reference, translated `(0, +0.45, 0)`. Every
  DOF-bearing joint (revolute) and rigid-body link had `_r` appended to its
  name (`panda_joint1_r`, `finger_joint_r`, `base_link_r`, ...) so IsaacLab's
  flattened `data.joint_names` / `data.body_names` arrays (which key by prim
  *name*, not full path) have no collisions with the left arm. Fixed (0-DOF)
  joints — `rootJoint`, `panda_hand_joint`, `panda_joint8`, the two gripper
  `FixedJoint`s — were intentionally left unrenamed; IsaacLab does not track
  fixed joints by name, so the duplicate names there are harmless.

Both `/robot/left` and `/robot/right` had the `ArticulationRootAPI` they each
inherited from the referenced `/panda` prim removed, and the API was applied
fresh, once, on `/robot` — otherwise PhysX would see two separate
Articulations instead of one.

A PhysX Articulation must also be a single *connected* tree, not two
disconnected islands. The naive composition — each arm keeping its own
"fixed to world" `rootJoint` — produced exactly that (two islands sharing one
`ArticulationRootAPI`); IsaacLab silently exposed only one island's joints in
`data.joint_names` (7 entries, not 14 — no error). Fixed by deleting the right
arm's own `rootJoint` and adding one new `PhysicsFixedJoint`
(`/robot/left/panda_link0/link_bridge_to_right`) rigidly attaching
`panda_link0_r` to `panda_link0` with the `(0, 0.9, 0)` offset baked into the
joint's local pose: world → `panda_link0` (left, original `rootJoint`) → left
arm chain, and → `panda_link0_r` (right, the new bridging joint) → right arm
chain.

**Important:** the shared `/robot` root must be named literally `"robot"` —
`docs/robots.md` states this plainly ("The field must be named `robot`") for
every RoboLab robot, single- or multi-articulation; it is not specific to
this asset. An earlier attempt at this asset used `robot_left`/`robot_right`
instead and hit a silent `env.step()` segfault (no Python exception, no OOM)
before this was traced back to the naming.

## Regenerating

Three scripts perform the composition (all need to run inside an IsaacLab
Python process, i.e. after `AppLauncher` has bootstrapped Kit — plain
`pxr` imports don't work standalone in this venv):

1. `compose_step_a.py` — creates the new stage, adds the two references with
   their y-offsets, fixes up `ArticulationRootAPI`, then flattens the result
   (`Usd.Stage.Flatten()`) into concrete local prim specs. This flatten step
   is required before step 2: USD refuses to rename an "ancestral" prim (one
   whose spec only exists via a reference arc).
2. `compose_step_b.py` — loads the flattened stage into the Kit USD context
   (`omni.usd.get_context().open_stage(...)`, not a bare `Usd.Stage.Open()` —
   `omni.kit.commands.execute("MovePrim", ...)` operates on the *context's*
   active stage) and renames the right arm's joint/body prims, deepest path
   first (so a child's precomputed old path is still valid when it's moved,
   before its parent gets renamed out from under it).
3. `compose_step_c.py` — removes the right arm's own `rootJoint` and adds the
   bridging `PhysicsFixedJoint` described above, connecting the two arms into
   one tree.

Run with, e.g.:

```bash
OMNI_KIT_ACCEPT_EULA=Y PYTHONPATH=. .venv/bin/python3 assets/robots/franka_bimanual/compose_step_a.py
OMNI_KIT_ACCEPT_EULA=Y PYTHONPATH=. .venv/bin/python3 assets/robots/franka_bimanual/compose_step_b.py
OMNI_KIT_ACCEPT_EULA=Y PYTHONPATH=. .venv/bin/python3 assets/robots/franka_bimanual/compose_step_c.py
```

Also update `robolab/robots/franka_bimanual.py`'s `init_state.joint_pos` and
action/observation joint-name lists to match if the naming scheme changes
(they currently assume the left arm keeps its original names and the right
arm has every DOF-bearing joint/body suffixed `_r`).
