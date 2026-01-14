#!/usr/bin/env python3
"""
Mock ROS2 JSONService Server for MiracleRobot testing.

Provides JSONService that handles getCurTeleopState and setTarTeleopState commands.

Usage:
    source /opt/ros/jazzy/setup.bash
    source /home/ljw/projects/lerobotpiper/ros2/install/setup.bash
    python3 mock_robot_service.py
"""

import argparse
import rclpy
from rclpy.node import Node
from robot_msg.srv import JSONService, MotionJoints
import json
import time


# Static data for testing
STATIC_JOINT_POSITIONS = [0.0,0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # 7 joints in radians
STATIC_EE_POSE = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]  # x,y,z,qx,qy,qz,qw


class MockJSONServiceNode(Node):
    """Mock ROS2 JSONService node for MiracleRobot."""

    def __init__(self, service_name: str):
        super().__init__('mock_json_service')

        self.json_srv = self.create_service(
            JSONService,
            service_name,
            self.json_callback
        )

        # Hand service
        self.hand_srv = self.create_service(
            MotionJoints,
            '/motion/srv/set_hand_joints_angles',
            self.hand_callback
        )

        self.get_logger().info(f'Mock JSONService started at {service_name}')
        self.get_logger().info('Mock MotionJoints (hand) service started at /motion/srv/set_hand_joints_angles')

    def json_callback(self, request, response):
        """Handle JSON commands."""
        try:
            json_data = json.loads(request.json_request)
            command = json_data.get("command", "")
            hardware_type = json_data.get("hardware_type", "right_arm")

            if command == "getCurTeleopState":
                result = {
                    "msg": str(int(time.time() * 1000)),
                    "code": 0,
                    "data": {
                        'cur_grasp_type': 0,
                        'cur_hand_joint': [0, 0, 1, 0, 0, 0, 0],
                        "cur_joint": STATIC_JOINT_POSITIONS,
                        "cur_pos": STATIC_EE_POSE,
                    }
                }
                self.get_logger().info(f'[GetState] {hardware_type} -> joints={STATIC_JOINT_POSITIONS[:]}...')

            elif command == "setTarTeleopState":
                tar_pose = json_data.get("tar_pose", [0.0] * 7)
                result = {
                    "msg": str(int(time.time() * 1000)),
                    "code": 0,
                    "data": {
                        "tar_joint": STATIC_JOINT_POSITIONS,  # Return static joint as IK result
                    }
                }
                self.get_logger().info(f'[SetPose] {hardware_type} -> tar_pose={tar_pose[:]}...')

            else:
                result = {
                    "msg": str(int(time.time() * 1000)),
                    "code": -1,
                    "data": {"error": f"Unknown command: {command}"}
                }
                self.get_logger().warning(f'Unknown command: {command}')

            response.json_response = json.dumps(result)

        except json.JSONDecodeError as e:
            response.json_response = json.dumps({
                "msg": str(int(time.time() * 1000)),
                "code": -1,
                "data": {"error": str(e)}
            })

        return response

    def hand_callback(self, request, response):
        """Handle hand/gripper commands."""
        try:
            json_data = json.loads(request.json_request)
            hardware_type = json_data.get("hardware_type", "right_hand")
            grasp_type = json_data.get("grasp_type", "open")

            result = {
                "code": 0,
                "data": None,
                "msg": "执行成功"
            }
            self.get_logger().info(f'[SetHand] {hardware_type} -> grasp_type={grasp_type}')
            response.json_response = json.dumps(result)

        except json.JSONDecodeError as e:
            response.json_response = json.dumps({
                "code": -1,
                "data": None,
                "msg": str(e)
            })

        return response


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--service', default='/internal/json_command_service', help='Service name')
    args = parser.parse_args()

    rclpy.init()
    node = MockJSONServiceNode(args.service)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
