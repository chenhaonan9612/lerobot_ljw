"""WebSocketPolicy 配置类"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class WebSocketPolicyConfig:
    """WebSocket Policy 配置

    Args:
        host: WebSocket 服务器地址，支持 ws:// 或 wss:// 前缀
        port: WebSocket 服务器端口，如果 host 已包含端口则可为 None
        api_key: 可选的 API 密钥用于认证

        image_size: 图像 resize 目标尺寸（正方形）
        image_keys: 观测图像键映射 {robot_key: server_key}
        state_key: 状态观测的键名

        n_action_steps: 每次从 action chunk 中取出的步数

        device: 输出 tensor 的设备
        use_amp: 是否使用自动混合精度（兼容接口，实际不使用）
    """

    # 连接配置
    host: str = "localhost"
    port: Optional[int] = 8000
    api_key: Optional[str] = None

    # 图像处理配置
    image_size: int = 224

    # 观测键映射
    image_keys: dict = field(
        default_factory=lambda: {
            "observation.images.front": "observation/main_image",
            "observation.images.wrist": "observation/wrist_image",
        }
    )
    state_key: str = "observation.state"

    # Action chunking 配置
    n_action_steps: int = 1

    # 设备配置（兼容 PreTrainedPolicy）
    device: str = "cpu"
    use_amp: bool = False
