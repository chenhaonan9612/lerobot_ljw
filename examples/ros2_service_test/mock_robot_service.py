#!/usr/bin/env python3
"""
Mock ROS2 Service Server for MiracleRobot testing.

Provides two services using standard ROS2 message types:
- /{arm}/get_robot_state: Returns static joint positions and EE pose
- /{arm}/send_pose_command: Accepts pose command, returns static control_joint

Usage:
    source /opt/ros/jazzy/setup.bash
    python3 mock_robot_service.py --arm right_arm
"""

import argparse
import rclpy
from rclpy.node import Node
from std_srvs.srv import Trigger
from sensor_msgs.srv import SetCameraInfo
import json


# Static data for testing
STATIC_JOINT_POSITIONS = [0.0, -0.5, 0.3, 0.0, 0.8, 0.0, 0.0]  # 7 joints in radians
STATIC_EE_POSE = [0.3, 0.0, 0.4, 0.0, 0.0, 0.0, 1.0]  # x,y,z,qx,qy,qz,qw
STATIC_CONTROL_JOINT = [0.0, -0.5, 0.3, 0.0, 0.8, 0.0, 0.0]  # IK result


class MockRobotServiceNode(Node):
    """Mock ROS2 service node for MiracleRobot."""

    def __init__(self, arm_namespace: str):
        super().__init__('mock_robot_service')
        self.arm = arm_namespace

        # Create services using Trigger (simple request/response with string)
        self.get_state_srv = self.create_service(
            Trigger,
            f'/{arm_namespace}/get_robot_state',
            self.get_state_callback
        )
        self.send_pose_srv = self.create_service(
            Trigger,
            f'/{arm_namespace}/send_pose_command',
            self.send_pose_callback
        )

        self.get_logger().info(f'Mock robot services started for {arm_namespace}')
        self.get_logger().info(f'  - /{arm_namespace}/get_robot_state')
        self.get_logger().info(f'  - /{arm_namespace}/send_pose_command')

    def get_state_callback(self, request, response):
        """Return static robot state."""
        data = {
            'cur_joint_positions': STATIC_JOINT_POSITIONS,
            'cur_ee_pose': STATIC_EE_POSE,
        }
        response.success = True
        response.message = json.dumps(data)
        self.get_logger().info(f'[GetState] joints={STATIC_JOINT_POSITIONS[:3]}..., ee_pose={STATIC_EE_POSE[:3]}...')
        return response

    def send_pose_callback(self, request, response):
        """Accept pose command and return static control_joint."""
        data = {'control_joint': STATIC_CONTROL_JOINT}
        response.success = True
        response.message = json.dumps(data)
        self.get_logger().info(f'[SendPose] Received command, returning control_joint={STATIC_CONTROL_JOINT[:3]}...')
        return response


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', default='right_arm', help='Arm namespace')
    args = parser.parse_args()

    rclpy.init()
    node = MockRobotServiceNode(args.arm)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
