"""Compatibility shim for running the Piper teleop plugin from a source checkout.

The repository uses an outer project directory and an inner Python package with
the same name. When the plugin is not installed and code is executed directly
from the repo root, ``import lerobot_teleoperator_piper_gamepad`` resolves to
the outer directory unless we expose the inner package path here.
"""

from pathlib import Path

_INNER_PACKAGE_DIR = Path(__file__).resolve().parent / "lerobot_teleoperator_piper_gamepad"

# Point submodule imports such as `lerobot_teleoperator_piper_gamepad.piper_gamepad`
# at the real implementation package in local source checkouts.
__path__ = [str(_INNER_PACKAGE_DIR)]

from .config_piper_gamepad import PiperGamepadTeleopConfig
from .piper_gamepad import PiperGamepadTeleop
from .gamepad_utils import PiperGamepadController

__all__ = [
    "PiperGamepadTeleopConfig",
    "PiperGamepadTeleop",
    "PiperGamepadController",
]

