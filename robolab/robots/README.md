# Built-in Robots

This is the canonical list of robot embodiments that ship with RoboLab. For how to *use* a robot
(registration wiring, defining your own robot, contact grippers, wrist cameras), see
[`docs/robots.md`](../../docs/robots.md).

| | Robot | Embodiment | Action spaces | Cameras |
|---|-------|------------|---------------|---------|
| <img src="../../docs/images/robots/droid.png" width="480"> | **DROID**<br>(Franka + Robotiq 2F-85)<br>`droid.py` | `single-arm` `fixed-base` `parallel-jaw` | joint position, absolute EE IK, relative EE IK | wrist |
| <img src="../../docs/images/robots/franka.png" width="480"> | **Franka Panda**<br>`franka.py`, `franka_high_pd.py` | `single-arm` `fixed-base` `parallel-jaw` | joint position, absolute EE IK, relative EE IK | — |
| <img src="../../docs/images/robots/kinova_gen3.png" width="480"> | **Kinova Gen3**<br>(Gen3 7-DoF + Robotiq 2F-85)<br>`kinova_gen3.py` | `single-arm` `fixed-base` `parallel-jaw` | joint position | wrist |
| *(no rendered still yet)* | **Google Robot**<br>(SimplerEnv Fractal, 7-DoF + fixed mobile base)<br>`google_robot.py` | `single-arm` `fixed-base` `parallel-jaw` | absolute EE IK, relative EE IK | head (no wrist; optional synthetic wrist) |
| *(no rendered still yet)* | **WidowX**<br>(SimplerEnv Bridge, Interbotix wx250s, 6-DoF)<br>`widowx.py` | `single-arm` `fixed-base` `parallel-jaw` | absolute EE IK, relative EE IK | none (optional synthetic wrist) |

Gripper convention for all binary gripper actions: a scalar per gripper, `> 0.5` closes, `≤ 0.5` opens.
Quaternions are `(w, x, y, z)`; absolute IK targets are expressed in the robot root frame, translations in meters.

---

## DROID (Franka + Robotiq 2F-85)

`tags: single-arm · fixed-base · parallel-jaw · wrist-cam · gravity-disabled · high-PD · benchmark-default`

The default benchmark embodiment: a Franka Panda arm with a Robotiq 2F-85 gripper, matching the
[DROID](https://droid-dataset.github.io/) platform. High PD gains (400/80) with gravity disabled on the
arm, plus a 720p wrist camera whose intrinsics are calibrated to match pi05 / DreamZero training data.

| Action config | Layout | Dim |
|---------------|--------|-----|
| `DroidJointPositionActionCfg` | 7 arm joint targets + binary gripper | 8 |
| `DroidIKActionCfg` | absolute EE pose `(x, y, z, qw, qx, qy, qz)` + binary gripper | 8 |
| `DroidRelIKActionCfg` | relative EE pose `(dx, dy, dz, droll, dpitch, dyaw)` + binary gripper | 7 |

- **Config classes:** `DroidCfg` (robot + wrist camera + EE frame transformers)
- **Proprioception:** `ProprioceptionObservationCfg` — arm joint positions, gripper open fraction,
  EE pose (both the gripper mount flange `ee_*` and the rotated control frame `eef_*`)
- **Contact gripper:** `{"gripper": ...left_inner_finger}`
- **Registrations:** `robolab/registrations/droid/` (jointpos, abs-IK, rel-IK, lighting/background variations)

```python
from robolab.robots.droid import DroidCfg, DroidJointPositionActionCfg, contact_gripper
```

## Franka Panda

`tags: single-arm · fixed-base · parallel-jaw`

A stock Franka Panda with its factory finger gripper. Two articulation variants share the same action
configs: `franka.py` with standard PD gains (80/4), and `franka_high_pd.py` with high gains (400/80)
and gravity disabled (better target tracking for policy control).

| Action config | Layout | Dim |
|---------------|--------|-----|
| `FrankaJointPositionActionCfg` | 7 arm joint targets + binary gripper | 8 |
| `FrankaIKActionCfg` | absolute EE pose `(x, y, z, qw, qx, qy, qz)` + binary gripper | 8 |
| `FrankaRelIKActionCfg` | relative EE pose `(dx, dy, dz, droll, dpitch, dyaw)` + binary gripper | 7 |

- **Config classes:** `FrankaCfg` (one per variant file; action configs in `franka_definitions.py`)
- **Proprioception:** EE frame pose and finger joint positions (`franka_definitions.py`)
- **Contact gripper:** `{"gripper": ...panda_leftfinger}`

```python
from robolab.robots.franka import FrankaCfg                      # standard PD
from robolab.robots.franka_high_pd import FrankaCfg              # high PD, gravity disabled
from robolab.robots.franka_definitions import FrankaJointPositionActionCfg, contact_gripper
```

## Kinova Gen3 (Gen3 7-DoF + Robotiq 2F-85)

`tags: single-arm · fixed-base · parallel-jaw · wrist-cam · gravity-disabled`

A Kinova Gen3 7-DoF arm with a Robotiq 2F-85 gripper, welded to the world at the base
(`fix_root_link=True`, gravity disabled on the arm). The USD is vendored under
`assets/robots/kinova_gen3_robotiq_2f85/` and derived from Kinova `ros2_kortex` and PickNik
`ros2_robotiq_gripper` at pinned revisions — see the README and license files in that folder.

The gripper's six joints are driven together from one binary action rather than through PhysX mimic
constraints; the signed per-joint targets live in `GRIPPER_JOINT_COMMANDS`.

| Action config | Layout | Dim |
|---------------|--------|-----|
| `KinovaJointPositionActionCfg` | 7 arm joint targets + binary gripper | 8 |

- **Config classes:** `KinovaGen3Cfg` (robot + wrist camera + EE frame transformer),
  `KinovaWristCameraCfg` (exposes the wrist camera to image observations)
- **Proprioception:** `KinovaProprioceptionObservationCfg` — arm joint positions, gripper open
  fraction, EE pose at `robotiq_85_base_link`
- **Contact gripper:** `{"gripper": ...robotiq_85_.*_finger_tip_link}`
- **Registrations:** `robolab/registrations/kinova/` (jointpos)

```python
from robolab.robots.kinova_gen3 import (
    KinovaGen3Cfg,
    KinovaJointPositionActionCfg,
    KinovaProprioceptionObservationCfg,
    contact_gripper,
)
```

Actuator gains are simulation defaults, not measured from hardware — this is a functional
simulation model rather than a calibrated digital twin.

## Google Robot (SimplerEnv Fractal, 7-DoF + fixed mobile base)

`tags: single-arm · fixed-base · parallel-jaw · head-cam · gravity-disabled`

A 7-DoF arm on a fixed mobile base with a 2-finger gripper, converted from SimplerEnv's
`googlerobot_description` URDF (see `assets/robots/google_robot/README.md` for provenance and the
asset-conversion diagnosis in `docs/available_robots.md`). Only an EE-pose action space is
registered — no pi0.5/Cosmos3 checkpoint targets this embodiment's action space, so there is no
joint-position checkpoint to match (see `docs/available_robots.md` §5).

The real robot has one fixed head camera and no wrist camera. `head_cam` carries that view;
`wrist_cam` is an optional RoboLab-added synthetic camera near the gripper, not present on the real
robot, selected via `camera_presets.WITH_SYNTHETIC_WRIST`.

| Action config | Layout | Dim |
|---------------|--------|-----|
| `GoogleRobotIKActionCfg` | absolute EE pose `(x, y, z, qw, qx, qy, qz)` + binary gripper | 8 |
| `GoogleRobotRelIKActionCfg` | relative EE pose `(dx, dy, dz, droll, dpitch, dyaw)` + binary gripper | 7 |

- **Config classes:** `GoogleRobotCfg` (robot + head camera + optional wrist camera + EE frame transformer),
  `HeadCameraCfg` / `WristCameraCfg` (expose the cameras to image observations)
- **Proprioception:** `ProprioceptionObservationCfg` — arm joint positions, gripper open fraction,
  EE pose at the recovered TCP frame (`eef_pos`/`eef_quat`)
- **Contact gripper:** `{"left": ...link_finger_left, "right": ...link_finger_right, "gripper": ["left", "right"]}`
- **Registrations:** `robolab/registrations/google_robot/` (EE-pose)

```python
from robolab.robots.google_robot import (
    GoogleRobotCfg,
    GoogleRobotIKActionCfg,
    ProprioceptionObservationCfg,
    contact_gripper,
)
```

Actuator gains are simulation defaults, not measured from hardware. The head camera's mount
transform comes from the source URDF; the synthetic wrist camera's orientation has not been
verified by rendering a frame.

## WidowX (SimplerEnv Bridge, Interbotix wx250s, 6-DoF)

`tags: single-arm · fixed-base · parallel-jaw · gravity-disabled`

A 6-DoF Interbotix wx250s arm with a 2-finger gripper, converted from SimplerEnv's
`widowx_description` URDF (see `assets/robots/widowx/README.md` for provenance). No pi0.5/Cosmos3
checkpoint targets this embodiment's action space, and the arm's 6 DoF never matched DROID's 7 in
the first place — only an EE-pose action space is registered (see `docs/available_robots.md` §5).

The real Bridge setup has no onboard camera at all — only external, fixed cameras. The scene-mounted
`OverShoulderLeftCameraCfg`/`OverShoulderRightCameraCfg` (same classes DROID/Kinova use) cover that
role unchanged. `wrist_cam` is an optional RoboLab-added synthetic camera near the gripper, not
present on the real robot, selected via `camera_presets.WITH_SYNTHETIC_WRIST`.

| Action config | Layout | Dim |
|---------------|--------|-----|
| `WidowXIKActionCfg` | absolute EE pose `(x, y, z, qw, qx, qy, qz)` + binary gripper | 8 |
| `WidowXRelIKActionCfg` | relative EE pose `(dx, dy, dz, droll, dpitch, dyaw)` + binary gripper | 7 |

- **Config classes:** `WidowXCfg` (robot + optional wrist camera + EE frame transformer),
  `WristCameraCfg` (exposes the optional wrist camera to image observations)
- **Proprioception:** `ProprioceptionObservationCfg` — arm joint positions, gripper open fraction,
  EE pose at the recovered TCP frame (`eef_pos`/`eef_quat`)
- **Contact gripper:** `{"left": ...left_finger_link, "right": ...right_finger_link, "gripper": ["left", "right"]}`
- **Registrations:** `robolab/registrations/widowx/` (EE-pose)

```python
from robolab.robots.widowx import (
    WidowXCfg,
    WidowXIKActionCfg,
    ProprioceptionObservationCfg,
    contact_gripper,
)
```

Actuator gains are simulation defaults, not measured from hardware. The synthetic wrist camera's
orientation has not been verified by rendering a frame.

---

Also in this folder: `delta_actions.py`, a helper that converts a target EE pose into a relative
(delta) pose action — used by trajectory replay, not an action space itself.

The robot stills above are rendered in an empty scene at each robot's reset posture.
