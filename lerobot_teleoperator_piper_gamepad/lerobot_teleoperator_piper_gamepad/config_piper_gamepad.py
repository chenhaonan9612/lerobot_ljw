from dataclasses import dataclass

from lerobot.teleoperators.config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("piper_gamepad")
@dataclass
class PiperGamepadTeleopConfig(TeleoperatorConfig):
    use_gripper: bool = True
    # 控制模式："joint"（关节空间增量）或 "pose"（位姿空间增量）
    control_mode: str = "joint"
