#!/usr/bin/env python
"""Test imports for MiracleRobot record script."""

import sys
sys.path.insert(0, "/home/ljw/projects/lerobotpiper/src")

def test_imports():
    """Test all required imports for record.py."""
    errors = []

    try:
        from lerobot.robots.miracle_robot_ros2.config_miracle_robot_ros2 import MiracleRobotROS2Config
        print("[OK] MiracleRobotROS2Config")
    except Exception as e:
        errors.append(f"MiracleRobotROS2Config: {e}")

    try:
        from lerobot.robots.miracle_robot_ros2.miracle_robot_ros2 import MiracleRobotROS2
        print("[OK] MiracleRobotROS2")
    except Exception as e:
        errors.append(f"MiracleRobotROS2: {e}")

    try:
        from lerobot.teleoperators.gamepad.configuration_gamepad import GamepadTeleopConfig
        print("[OK] GamepadTeleopConfig")
    except Exception as e:
        errors.append(f"GamepadTeleopConfig: {e}")

    try:
        from lerobot.teleoperators.gamepad.teleop_gamepad import GamepadTeleop
        print("[OK] GamepadTeleop")
    except Exception as e:
        errors.append(f"GamepadTeleop: {e}")

    try:
        from lerobot.processor.ros2_processor import EEDeltaToAbsoluteWithArmPrefix
        print("[OK] EEDeltaToAbsoluteWithArmPrefix")
    except Exception as e:
        errors.append(f"EEDeltaToAbsoluteWithArmPrefix: {e}")

    try:
        from lerobot.motors.miracle import MiracleMotorsBus, MIRACLE_SPECS
        print("[OK] MiracleMotorsBus, MIRACLE_SPECS")
    except Exception as e:
        errors.append(f"MiracleMotorsBus: {e}")

    if errors:
        print("\n=== ERRORS ===")
        for err in errors:
            print(f"[FAIL] {err}")
        return False

    print("\n=== All imports successful ===")
    return True


def test_config():
    """Test robot and teleop configuration."""
    from lerobot.robots.miracle_robot_ros2.config_miracle_robot_ros2 import MiracleRobotROS2Config
    from lerobot.teleoperators.gamepad.configuration_gamepad import GamepadTeleopConfig

    robot_config = MiracleRobotROS2Config(
        arm_namespace="right_arm",
        use_both_arms=False,
        control_mode="pose",
    )
    print(f"[OK] Robot config: arm={robot_config.arm_namespace}, mode={robot_config.control_mode}")

    teleop_config = GamepadTeleopConfig(
        use_gripper=True,
        control_mode="pose",
        gamepad_type="miracle",
    )
    print(f"[OK] Teleop config: gamepad_type={teleop_config.gamepad_type}")

    return True


def test_robot_instantiation():
    """Test robot instantiation (without connection)."""
    from lerobot.robots.miracle_robot_ros2.config_miracle_robot_ros2 import MiracleRobotROS2Config
    from lerobot.robots.miracle_robot_ros2.miracle_robot_ros2 import MiracleRobotROS2

    config = MiracleRobotROS2Config(arm_namespace="right_arm")
    robot = MiracleRobotROS2(config)

    print(f"[OK] Robot instantiated: {robot.name}")
    print(f"[OK] Observation features: {list(robot.observation_features.keys())[:5]}...")
    print(f"[OK] Action features: {list(robot.action_features.keys())[:5]}...")

    return True


if __name__ == "__main__":
    print("=== Testing MiracleRobot Record Script ===\n")

    print("1. Testing imports...")
    if not test_imports():
        sys.exit(1)

    print("\n2. Testing configuration...")
    if not test_config():
        sys.exit(1)

    print("\n3. Testing robot instantiation...")
    if not test_robot_instantiation():
        sys.exit(1)

    print("\n=== All tests passed ===")
