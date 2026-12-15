# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generic bimanual wrapper around a single-arm DROID-contract InferenceClient.

No publicly released pi0.5 or Cosmos3 checkpoint is trained for a true
bimanual action space (RoboMind's dual-Franka embodiment is domain id 12 in
cosmos-framework's EMBODIMENT_TO_DOMAIN_ID, distinct from DROID's domain id
8, and no policy checkpoint targeting domain 12 is publicly available). This
wrapper instead drives each arm as an independent DROID-contract query
against the same single-arm checkpoint, concatenating the two 8-dim actions
into one 16-dim [left(7+1), right(7+1)] action. There is no cross-arm
coordination: each arm's policy call is unaware the other arm exists.
"""

import numpy as np

from robolab.eval.base_client import InferenceClient


def _slice_side(raw_obs: dict, side: str) -> dict:
    """Reshape a bimanual-Franka raw_obs into the single-arm DROID contract for one side."""
    image_obs = dict(raw_obs["image_obs"])
    image_obs["wrist_cam"] = image_obs.pop(f"wrist_cam_{side}")
    other_side = "right" if side == "left" else "left"
    image_obs.pop(f"wrist_cam_{other_side}", None)

    proprio_obs = {
        "arm_joint_pos": raw_obs["proprio_obs"][f"{side}_arm_joint_pos"],
        "gripper_pos": raw_obs["proprio_obs"][f"{side}_gripper_pos"],
    }
    return {"image_obs": image_obs, "proprio_obs": proprio_obs}


class BimanualDualClient(InferenceClient):
    """Wraps two independent instances of a single-arm ``InferenceClient``."""

    def __init__(self, client_cls: type[InferenceClient], *args, **kwargs) -> None:
        super().__init__()
        self.left = client_cls(*args, **kwargs)
        self.right = client_cls(*args, **kwargs)
        self.open_loop_horizon = self.left.open_loop_horizon

    def begin_episode(self, episode_idx: int) -> None:
        super().begin_episode(episode_idx)
        self.left.begin_episode(episode_idx)
        self.right.begin_episode(episode_idx)

    def infer(self, obs: dict, instruction: str, *, env_id: int = 0) -> dict:
        left_out = self.left.infer(_slice_side(obs, "left"), instruction, env_id=env_id)
        right_out = self.right.infer(_slice_side(obs, "right"), instruction, env_id=env_id)
        action = np.concatenate([left_out["action"], right_out["action"]], axis=-1)
        viz = None
        if left_out["viz"] is not None and right_out["viz"] is not None:
            viz = np.concatenate([left_out["viz"], right_out["viz"]], axis=1)
        return {"action": action, "viz": viz}

    def reset(self, *, env_id: int | None = None) -> None:
        self.left.reset(env_id=env_id)
        self.right.reset(env_id=env_id)

    def close(self) -> None:
        self.left.close()
        self.right.close()

    # infer() is overridden entirely; these hooks are never called.
    def _extract_observation(self, raw_obs, *, env_id: int = 0) -> dict:
        raise NotImplementedError("BimanualDualClient overrides infer() directly")

    def _pack_request(self, extracted_obs: dict, instruction: str):
        raise NotImplementedError("BimanualDualClient overrides infer() directly")

    def _query_server(self, request):
        raise NotImplementedError("BimanualDualClient overrides infer() directly")

    def _unpack_response(self, response) -> np.ndarray:
        raise NotImplementedError("BimanualDualClient overrides infer() directly")
