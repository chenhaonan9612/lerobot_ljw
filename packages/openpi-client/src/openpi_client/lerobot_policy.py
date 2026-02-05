"""WebSocketPolicy - 适配 LeRobot record_loop 的 WebSocket 策略客户端"""

import logging
from typing import Any, Callable

import numpy as np
import torch
from torch import Tensor, nn

from openpi_client import image_tools
from openpi_client.config import WebSocketPolicyConfig
from openpi_client.websocket_client_policy import WebsocketClientPolicy


def make_passthrough_preprocessor():
    """创建一个空的 pass-through preprocessor

    用于 WebSocketPolicy，因为数据预处理在 _prepare_observation() 中完成。

    Returns:
        PassthroughProcessor 实例
    """
    return PassthroughProcessor(name="websocket_preprocessor")


def make_passthrough_postprocessor():
    """创建一个空的 pass-through postprocessor

    用于 WebSocketPolicy，action 已经在 select_action() 中处理完成。

    Returns:
        PassthroughProcessor 实例
    """
    return PassthroughProcessor(name="websocket_postprocessor")


class PassthroughProcessor:
    """空的 pass-through 处理器

    用于 WebSocketPolicy，使其能够与 record_loop 兼容。
    数据原样传递，不做任何处理。
    """

    def __init__(self, name: str = "passthrough"):
        self.name = name

    def __call__(self, data: Any) -> Any:
        """原样返回数据"""
        return data

    def reset(self) -> None:
        """重置处理器状态（无操作）"""
        pass


class WebSocketPolicy(nn.Module):
    """WebSocket Policy 适配 LeRobot 的 record_loop

    通过 WebSocket 连接远程推理服务器，实现策略推理。
    内部使用 action chunking 缓存机制，减少网络请求次数。

    Example:
        >>> config = WebSocketPolicyConfig(
        ...     host="localhost",
        ...     port=8000,
        ...     image_keys={
        ...         "observation.images.front": "observation/main_image",
        ...     },
        ... )
        >>> policy = WebSocketPolicy(config)
        >>> action = policy.select_action(batch)
    """

    config_class = WebSocketPolicyConfig
    name = "websocket"

    def __init__(self, config: WebSocketPolicyConfig):
        super().__init__()
        self.config = config

        # 内部 WebSocket 客户端
        self._client = WebsocketClientPolicy(
            host=config.host,
            port=config.port,
            api_key=config.api_key,
        )

        # Action chunking 缓存
        self._action_queue: list[np.ndarray] = []

        logging.info(f"WebSocketPolicy initialized, connected to {config.host}:{config.port}")

    def reset(self):
        """重置 action 缓存"""
        self._action_queue = []

    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        """从缓存中选择 action，必要时请求新的 chunk

        Args:
            batch: 包含观测数据的字典，键为 observation.images.*, observation.state 等

        Returns:
            action tensor，形状为 [action_dim] 或 [n_action_steps, action_dim]
        """
        # 如果队列为空，请求新的 action chunk
        if len(self._action_queue) == 0:
            obs = self._prepare_observation(batch)
            result = self._client.infer(obs)

            # 服务端返回 action chunk: [horizon, action_dim]
            action_chunk = result["actions"]

            # 将 chunk 拆分存入队列
            for i in range(len(action_chunk)):
                self._action_queue.append(action_chunk[i])

            logging.debug(f"Received action chunk with {len(action_chunk)} steps")

        # 从队列取出 n_action_steps 个 action
        actions = []
        for _ in range(min(self.config.n_action_steps, len(self._action_queue))):
            actions.append(self._action_queue.pop(0))

        # 返回 action
        if len(actions) == 1:
            action = actions[0]
        else:
            action = np.stack(actions, axis=0)

        return torch.from_numpy(action).to(self.config.device)

    def _prepare_observation(self, batch: dict[str, Tensor]) -> dict[str, Any]:
        """准备发送给服务端的 observation

        Args:
            batch: 包含观测数据的字典

        Returns:
            格式化后的 observation 字典，用于发送到服务端
        """
        obs: dict[str, Any] = {}

        # 处理图像
        for robot_key, server_key in self.config.image_keys.items():
            if robot_key in batch:
                img = batch[robot_key]
                # 转换为 numpy
                if isinstance(img, Tensor):
                    img = img.numpy()

                # 处理 batch 维度 - 取第一个样本
                if img.ndim == 4:  # [B, H, W, C] or [B, C, H, W]
                    img = img[0]

                # 如果是 [C, H, W] 格式，转换为 [H, W, C]
                if img.ndim == 3 and img.shape[0] in [1, 3]:
                    img = np.transpose(img, (1, 2, 0))

                # 先转换为 uint8（PIL Image.fromarray 需要 uint8）
                img = image_tools.convert_to_uint8(img)

                # resize with pad
                img = image_tools.resize_with_pad(
                    img, self.config.image_size, self.config.image_size
                )

                obs[server_key] = img

        # 处理状态
        if self.config.state_key in batch:
            state = batch[self.config.state_key]
            if isinstance(state, Tensor):
                state = state.numpy()
            # 处理 batch 维度
            if state.ndim == 2:
                state = state[0]
            obs["observation/state"] = state

        # 处理 prompt/task
        if "task" in batch:
            task = batch["task"]
            if isinstance(task, (list, tuple)):
                task = task[0]
            obs["prompt"] = task

        return obs

    def get_server_metadata(self) -> dict:
        """获取服务端元数据"""
        return self._client.get_server_metadata()

    # 以下方法为兼容 PreTrainedPolicy 接口，实际不使用
    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        """前向传播 - WebSocketPolicy 不支持本地训练"""
        raise NotImplementedError("WebSocketPolicy 不支持本地训练，请使用 select_action()")

    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        """预测 action chunk - 请使用 select_action 代替"""
        raise NotImplementedError("请使用 select_action() 代替")

    def get_optim_params(self) -> dict:
        """获取优化器参数 - WebSocketPolicy 不支持训练"""
        return {}
