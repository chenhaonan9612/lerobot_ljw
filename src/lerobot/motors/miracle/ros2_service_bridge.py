#!/usr/bin/env python3
"""
ROS2 Service Bridge Node for MiracleRobot.

This script runs in ROS2's Python environment and communicates with
LeRobot (Python 3.10) via stdin/stdout JSON protocol.

Uses ROS2 Service for synchronous request-response communication.

Usage:
    source /opt/ros/jazzy/setup.bash
    python3 ros2_service_bridge.py --arm right_arm
"""

import json
import sys
import argparse

import rclpy
from rclpy.node import Node

# TODO: Import actual ROS2 service types when available
# Example:
# from miracle_msgs.srv import GetRobotState, SendPoseCommand
#
# GetRobotState service should return:
#   - joint_positions: float64[7] (7 joint angles in radians)
#   - ee_pose: float64[7] (x, y, z, qx, qy, qz, qw)
#
# SendPoseCommand service should accept:
#   - pose: float64[7] (x, y, z, qx, qy, qz, qw)
# And return:
#   - control_joint: float64[7] (IK-computed joint positions)


def get_joint_names(arm_namespace: str) -> list[str]:
    """Generate joint names based on arm namespace."""
    return [f"{arm_namespace}_joint{i}" for i in range(1, 8)]


class ROS2ServiceBridgeNode(Node):
    """ROS2 Service bridge node for MiracleRobot communication."""

    def __init__(
        self,
        arm_namespace: str,
        get_state_service: str,
        send_pose_service: str,
    ):
        super().__init__("miracle_robot_ros2_bridge")
        self.arm_namespace = arm_namespace
        self.joint_names = get_joint_names(arm_namespace)
        self.get_state_service = get_state_service
        self.send_pose_service = send_pose_service

        # TODO: Create service clients when service URLs are provided
        # if get_state_service:
        #     self.get_state_client = self.create_client(GetRobotState, get_state_service)
        # if send_pose_service:
        #     self.send_pose_client = self.create_client(SendPoseCommand, send_pose_service)

        self.get_logger().info(f"Service bridge ready for {arm_namespace}")
        self.get_logger().info(f"  get_state_service: {get_state_service or 'TODO'}")
        self.get_logger().info(f"  send_pose_service: {send_pose_service or 'TODO'}")

    def get_state(self) -> dict:
        """Get robot state via ROS2 Service."""
        # TODO: Implement actual service call
        # if self.get_state_client and self.get_state_client.wait_for_service(timeout_sec=1.0):
        #     request = GetRobotState.Request()
        #     future = self.get_state_client.call_async(request)
        #     rclpy.spin_until_future_complete(self, future, timeout_sec=1.0)
        #     if future.result():
        #         return {
        #             "cur_joint_positions": list(future.result().joint_positions),
        #             "cur_ee_pose": list(future.result().ee_pose),
        #         }

        # Return placeholder data for now
        return {
            "cur_joint_positions": [0.0] * 7,
            "cur_ee_pose": [0.0] * 7,
        }

    def send_pose_command(self, pose: list) -> dict:
        """Send pose command via ROS2 Service and get control_joint back."""
        if len(pose) != 7:
            self.get_logger().error(f"Expected 7 pose values, got {len(pose)}")
            return {"control_joint": [0.0] * 7}

        # TODO: Implement actual service call
        # if self.send_pose_client and self.send_pose_client.wait_for_service(timeout_sec=1.0):
        #     request = SendPoseCommand.Request()
        #     request.pose = pose
        #     future = self.send_pose_client.call_async(request)
        #     rclpy.spin_until_future_complete(self, future, timeout_sec=1.0)
        #     if future.result():
        #         return {"control_joint": list(future.result().control_joint)}

        # Return placeholder data for now
        return {"control_joint": [0.0] * 7}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="right_arm", help="Arm namespace")
    parser.add_argument("--get-state-service", default="", help="Get state service URL")
    parser.add_argument("--send-pose-service", default="", help="Send pose service URL")
    args = parser.parse_args()

    rclpy.init()
    node = ROS2ServiceBridgeNode(
        args.arm,
        args.get_state_service,
        args.send_pose_service,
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
