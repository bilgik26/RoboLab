# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

from openpi_client import image_tools, websocket_client_policy
from scipy.spatial.transform import Rotation

from robolab.eval.base_client import InferenceClient

logger = logging.getLogger(__name__)


class Cosmos3Client(InferenceClient):
    """ """

    IMAGE_W = 640
    IMAGE_H = 360
    OPEN_LOOP_HORIZON = 32

    def __init__(
        self,
        remote_host: str = "localhost",
        remote_port: int = 8000,
        left_camera_key: str = "over_shoulder_left_camera",
        right_camera_key: str = "over_shoulder_right_camera",
        action_space: Literal["joint_pos", "midtrain"] = "joint_pos",
        eef_rot_offset: tuple[float, float, float, float] | None = None,
    ):
        """
        Args:
            left_camera_key: image_obs key of the first exterior view. Robots
                with a single exterior view under another name (Google Robot's
                head_cam) pass their own key here.
            right_camera_key: image_obs key of the second exterior view.
            action_space: Must match the server's ``--action-space``.
                "joint_pos" sends arm joint positions and gets 7 joint targets
                + gripper. "midtrain" sends the end-effector pose and gets
                absolute end-effector poses + gripper, for envs registered
                with an absolute IK action ``(x, y, z, qw, qx, qy, qz, gripper)``.
            eef_rot_offset: "midtrain" only. Rotation (w, x, y, z) of the
                observed eef_frame in the body that the IK action controls, for
                robots whose action body is not eef_frame itself (DROID, see
                DroidIKActionCfg). None: the two frames coincide.

        The wrist and right views are optional: a robot without one (Google
        Robot and WidowX have no wrist camera and one exterior view - see
        docs/available_robots.md) has no such key in image_obs, and that part of
        the composed frame is sent as zeros.
        """
        super().__init__()
        self._remote_host = remote_host
        self._remote_port = remote_port
        self._left_camera_key = left_camera_key
        self._right_camera_key = right_camera_key
        self._action_space = action_space
        self._eef_rot_offset = eef_rot_offset

        self._image_w = self.IMAGE_W
        self._image_h = self.IMAGE_H

        self.open_loop_horizon = self.OPEN_LOOP_HORIZON

        display = f"{self._remote_host}:{self._remote_port}"
        print(f"[{self.__class__.__name__}] Awaiting for server on {display} to be ready...")
        self.client = self._connect()
        print(f"[{self.__class__.__name__}] Connected to {display}.")

    def _connect(self) -> websocket_client_policy.WebsocketClientPolicy:
        """ """
        return websocket_client_policy.WebsocketClientPolicy(self._remote_host, self._remote_port)

    def _infer_with_retry(self, request: dict, max_retries: int = 3) -> dict:
        """ """
        import websockets.exceptions

        for attempt in range(max_retries):
            try:
                return self.client.infer(request)
            except (
                websockets.exceptions.ConnectionClosedError,
                websockets.exceptions.ConnectionClosedOK,
                OSError,
            ) as e:
                if attempt + 1 >= max_retries:
                    raise
                logger.warning(
                    "[%s] Connection lost (%s), reconnecting (attempt %d/%d)...",
                    self.__class__.__name__,
                    e,
                    attempt + 1,
                    max_retries,
                )
                self.client = self._connect()
                # Flush chunk cache so all envs re-request on next step.
                self._chunks.clear()
                self._counters.clear()

    def _image_or_zeros(self, image_obs: dict, key: str, env_id: int) -> np.ndarray:
        """Return the resized view, or zeros if this robot has no such camera."""
        if key not in image_obs:
            return np.zeros((self._image_h, self._image_w, 3), dtype=np.uint8)
        return image_tools.resize_with_pad(image_obs[key][env_id].cpu().numpy(), self._image_h, self._image_w)

    def _extract_observation(self, raw_obs: dict, *, env_id: int = 0) -> dict:
        """ """
        image_obs = raw_obs["image_obs"]
        left_image = image_obs[self._left_camera_key][env_id].cpu().numpy()
        left_image = image_tools.resize_with_pad(left_image, self._image_h, self._image_w)

        proprio_obs = raw_obs["proprio_obs"]
        extracted = {
            "left_image": left_image,
            "right_image": self._image_or_zeros(image_obs, self._right_camera_key, env_id),
            "wrist_image": self._image_or_zeros(image_obs, "wrist_cam", env_id),
            "gripper_position": proprio_obs["gripper_pos"][env_id].cpu().numpy(),
        }
        if self._action_space == "midtrain":
            extracted["eef_pos"] = proprio_obs["eef_pos"][env_id].cpu().numpy()
            extracted["eef_quat"] = proprio_obs["eef_quat"][env_id].cpu().numpy()
        else:
            extracted["joint_position"] = proprio_obs["arm_joint_pos"][env_id].cpu().numpy()
        return extracted

    def _pack_request(self, extracted_obs: dict, instruction: str) -> dict:
        """ """
        # Compose wrist, left, and right views into a single frame.
        wrist = extracted_obs["wrist_image"]
        size = (self._image_h // 2, self._image_w // 2)
        left = torch.from_numpy(extracted_obs["left_image"]).permute(2, 0, 1).unsqueeze(0).float()
        left = F.interpolate(left, size=size, mode="bilinear")
        left = left.squeeze(0).permute(1, 2, 0).numpy().astype(wrist.dtype)
        right = torch.from_numpy(extracted_obs["right_image"]).permute(2, 0, 1).unsqueeze(0).float()
        right = F.interpolate(right, size=size, mode="bilinear")
        right = right.squeeze(0).permute(1, 2, 0).numpy().astype(wrist.dtype)
        image = np.concatenate((wrist, np.concatenate((left, right), axis=1)))

        request = {
            "observation/image": image,
            "observation/gripper_position": extracted_obs["gripper_position"],
            "prompt": instruction,
        }
        if self._action_space == "midtrain":
            request["observation/eef_pos"] = extracted_obs["eef_pos"]
            # RoboLab quaternions are (w, x, y, z); the server wants (x, y, z, w).
            request["observation/eef_quat"] = extracted_obs["eef_quat"][[1, 2, 3, 0]]
        else:
            request["observation/joint_position"] = extracted_obs["joint_position"]
        return request

    def _query_server(self, request: dict) -> dict:
        """ """
        return self._infer_with_retry(request)

    def _unpack_response(self, response: dict) -> np.ndarray:
        """ """
        action = np.asarray(response["action"])
        if self._action_space != "midtrain":
            return action
        # [T, 8]: pos(3) + quat_xyzw(4) + gripper(1), absolute poses of eef_frame.
        rotation = Rotation.from_quat(action[..., 3:7])
        if self._eef_rot_offset is not None:
            w, x, y, z = self._eef_rot_offset
            rotation = rotation * Rotation.from_quat([x, y, z, w]).inv()
        quat_wxyz = rotation.as_quat()[..., [3, 0, 1, 2]].astype(action.dtype)
        return np.concatenate([action[..., :3], quat_wxyz, action[..., 7:]], axis=-1)

    def _postprocess_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """ """
        chunk = chunk.copy()
        chunk[..., -1] = (chunk[..., -1] > 0.5).astype(chunk.dtype)
        return chunk

    def _build_visualization(self, extracted_obs: dict) -> np.ndarray:
        """ """
        left = extracted_obs["left_image"]
        wrist = extracted_obs["wrist_image"]
        right = extracted_obs["right_image"]
        return np.concatenate((left, wrist, right), axis=1)
