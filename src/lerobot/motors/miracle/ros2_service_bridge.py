#!/usr/bin/env python3
"""
ROS2 Service Bridge Node for MiracleRobot.

This script runs in ROS2's Python environment and communicates with
LeRobot (Python 3.10) via stdin/stdout JSON protocol.

Uses ROS2 JSONService for synchronous request-response communication.

Usage:
    source /opt/ros/jazzy/setup.bash
    python3 ros2_service_bridge.py --arm right_arm
"""

import json
import sys
import argparse

import rclpy
from rclpy.node import Node
from robot_msg.srv import JSONService, MotionJoints


def get_joint_names(arm_namespace: str) -> list[str]:
    """Generate joint names based on arm namespace."""
    return [f"{arm_namespace}_joint{i}" for i in range(1, 8)]


# 抓取类型映射 (与 HandGraspType 枚举对应)
GRASP_TYPE_NAMES = {
    1: "move_thumb",
    2: "bottle",
    3: "biscuit_box",
    4: "non_inflatable_snack_bags",
    5: "inflatable_snack_bag",
    6: "open",
}


class ROS2ServiceBridgeNode(Node):
    """ROS2 Service bridge node for MiracleRobot communication."""

    def __init__(
        self,
        arm_namespace: str,
        json_service: str,
        hand_service: str,
    ):
        super().__init__("miracle_robot_ros2_bridge")
        self.arm_namespace = arm_namespace
        self.joint_names = get_joint_names(arm_namespace)
        self.json_service = json_service
        self.hand_service = hand_service

        # Create JSONService client for arm
        self.json_client = self.create_client(JSONService, json_service)

        # Create MotionJoints client for hand
        self.hand_client = self.create_client(MotionJoints, hand_service)

        self.get_logger().info(f"Service bridge ready for {arm_namespace}")
        self.get_logger().info(f"  json_service: {json_service}")
        self.get_logger().info(f"  hand_service: {hand_service}")

    def get_state(self) -> dict:
        """Get robot state via ROS2 JSONService."""
        default_state = {
            "cur_joint_positions": [0.0] * 7,
            "cur_ee_pose": [0.0] * 7,
            "cur_hand_joint": [0.0] * 7,
        }

        if not self.json_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warning("JSONService not available")
            return default_state

        # Build request for getCurTeleopState
        json_data = {
            "hardware_type": self.arm_namespace,
            "command": "getCurTeleopState",
            "parameter": " "
        }

        request = JSONService.Request()
        request.json_request = json.dumps(json_data)

        future = self.json_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)

        if future.result():
            try:
                response = json.loads(future.result().json_response)
                if response.get("code") == 0:
                    data = response.get("data", {})
                    return {
                        "cur_grasp_type": data.get("cur_grasp_type", 0),
                        "cur_joint_positions": data.get("cur_joint", [0.0] * 7),
                        "cur_ee_pose": data.get("cur_pos", [0.0] * 7),
                        "cur_hand_joint": data.get("cur_hand_joint", [0.0] * 7),
                    }
            except json.JSONDecodeError as e:
                self.get_logger().error(f"JSON decode error: {e}")

        return default_state

    def send_pose_command(self, pose: list) -> dict:
        """Send pose command via ROS2 JSONService and get control_joint back."""
        if len(pose) != 7:
            self.get_logger().error(f"Expected 7 pose values, got {len(pose)}")
            return {"control_joint": [0.0] * 7}

        if not self.json_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warning("JSONService not available")
            return {"control_joint": [0.0] * 7}

        # Build request for setTarTeleopState
        json_data = {
            "hardware_type": self.arm_namespace,
            "command": "setTarTeleopState",
            "tar_pose": pose  # [x, y, z, qx, qy, qz, qw]
        }

        request = JSONService.Request()
        request.json_request = json.dumps(json_data)

        future = self.json_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)

        if future.result():
            try:
                response = json.loads(future.result().json_response)
                if response.get("code") == 0:
                    data = response.get("data", {})
                    return {"control_joint": data.get("tar_joint", [0.0] * 7)}
            except json.JSONDecodeError as e:
                self.get_logger().error(f"JSON decode error: {e}")

        return {"control_joint": [0.0] * 7}

    def send_hand_command(self, grasp_type: int) -> dict:
        """Send hand grasp command via ROS2 MotionJoints service."""
        self.get_logger().info(f"[send_hand_command] grasp_type={grasp_type}")
        if grasp_type not in GRASP_TYPE_NAMES:
            self.get_logger().warning(f"[send_hand_command] Invalid grasp_type: {grasp_type}, not in GRASP_TYPE_NAMES={list(GRASP_TYPE_NAMES.keys())}")
            return {"success": False}

        self.get_logger().info(f"[send_hand_command] Waiting for hand service...")
        if not self.hand_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warning("[send_hand_command] Hand service not available")
            return {"success": False}

        # Build request for hand control
        json_data = {
            "hardware_type": "right_hand" if self.arm_namespace == "right_arm" else "left_hand",
            "grasp_type": GRASP_TYPE_NAMES[grasp_type],
        }
        self.get_logger().info(f"[send_hand_command] Sending request: {json_data}")

        request = MotionJoints.Request()
        request.json_request = json.dumps(json_data)

        future = self.hand_client.call_async(request)
        self.get_logger().info(f"[send_hand_command] Waiting for response...")
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)

        if future.result():
            try:
                response = json.loads(future.result().json_response)
                self.get_logger().info(f"[send_hand_command] Response: {response}")
                success = response.get("code") == 0
                self.get_logger().info(f"Hand command {GRASP_TYPE_NAMES[grasp_type]}: {'success' if success else 'failed'}")
                return {"success": success}
            except json.JSONDecodeError as e:
                self.get_logger().error(f"[send_hand_command] JSON decode error: {e}")
        else:
            self.get_logger().warning(f"[send_hand_command] No result from future")

        return {"success": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="right_arm", help="Arm namespace")
    parser.add_argument("--json-service", default="/internal/json_command_service", help="JSONService URL")
    parser.add_argument("--hand-service", default="/motion/srv/set_hand_joints_angles", help="Hand service URL")
    args = parser.parse_args()

    rclpy.init()
    node = ROS2ServiceBridgeNode(
        args.arm,
        args.json_service,
        args.hand_service,
    )

    node.get_logger().info("Waiting for commands on stdin...")

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue

            try:
                cmd = json.loads(line)
                cmd_type = cmd.get("type")

                if cmd_type == "get_state":
                    state = node.get_state()
                    print(json.dumps({"type": "state", "data": state}), flush=True)

                elif cmd_type == "pose_cmd":
                    result = node.send_pose_command(cmd.get("pose", []))
                    print(json.dumps({
                        "type": "pose_response",
                        "control_joint": result["control_joint"],
                    }), flush=True)

                elif cmd_type == "hand_cmd":
                    result = node.send_hand_command(cmd.get("grasp_type", 0))
                    print(json.dumps({
                        "type": "hand_response",
                        "success": result["success"],
                    }), flush=True)

                elif cmd_type == "ping":
                    print(json.dumps({"type": "pong"}), flush=True)

                elif cmd_type == "shutdown":
                    break

                else:
                    print(json.dumps({"type": "error", "msg": f"Unknown: {cmd_type}"}), flush=True)

            except json.JSONDecodeError as e:
                print(json.dumps({"type": "error", "msg": str(e)}), flush=True)

    except KeyboardInterrupt:
        pass

    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
