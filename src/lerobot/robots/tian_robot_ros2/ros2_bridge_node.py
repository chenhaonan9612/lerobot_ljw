#!/usr/bin/env python3
"""
ROS2 Bridge Node for LeRobot TianRobot.

This script runs in ROS2's Python environment and communicates with
LeRobot (Python 3.10) via stdin/stdout JSON protocol.

Usage:
    source /opt/ros/jazzy/setup.bash
    python3 ros2_bridge_node.py --arm right_arm
"""

import json
import sys
import threading
import argparse

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped
import numpy as np


def get_joint_names(arm_namespace: str) -> list[str]:
    """Generate joint names based on arm namespace."""
    return [f"{arm_namespace}_joint{i}" for i in range(1, 8)]


class ROS2BridgeNode(Node):
    """ROS2 bridge node for LeRobot communication."""

    def __init__(self, arm_namespace: str):
        super().__init__("lerobot_ros2_bridge")
        self.arm_namespace = arm_namespace
        self.joint_names = get_joint_names(arm_namespace)

        # State storage
        self.cur_joint_positions = np.zeros(7, dtype=np.float32)
        self.cur_ee_pose = np.zeros(7, dtype=np.float32)
        self.ctrl_joint_positions = np.zeros(7, dtype=np.float32)
        self.ctrl_ee_pose = np.zeros(7, dtype=np.float32)
        self.state_lock = threading.Lock()

        # QoS for sensor data
        qos = rclpy.qos.QoSProfile(
            depth=10,
            reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT,
        )

        # Subscribers - current state
        self.create_subscription(
            JointState,
            f"/{arm_namespace}/teleoperation/cur_joint_states",
            self._cur_joint_cb,
            qos,
        )
        self.create_subscription(
            PoseStamped,
            f"/{arm_namespace}/teleoperation/cur_pose",
            self._cur_pose_cb,
            qos,
        )

        # Subscribers - control state
        self.create_subscription(
            JointState,
            f"/{arm_namespace}/teleoperation/control_joint_states",
            self._ctrl_joint_cb,
            qos,
        )
        self.create_subscription(
            PoseStamped,
            f"/{arm_namespace}/teleoperation/control_pose",
            self._ctrl_pose_cb,
            qos,
        )

        # Publishers
        self.joint_cmd_pub = self.create_publisher(
            JointState,
            f"/{arm_namespace}/teleoperate_joint_states",
            100,
        )
        self.pose_cmd_pub = self.create_publisher(
            PoseStamped,
            f"/{arm_namespace}/teleoperate_pose",
            100,
        )

        self.get_logger().info(f"Bridge node ready for {arm_namespace}")

    def _cur_joint_cb(self, msg: JointState):
        with self.state_lock:
            if len(msg.position) >= 7:
                self.cur_joint_positions = np.array(msg.position[:7], dtype=np.float32)

    def _cur_pose_cb(self, msg: PoseStamped):
        with self.state_lock:
            p, q = msg.pose.position, msg.pose.orientation
            self.cur_ee_pose = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w], dtype=np.float32)

    def _ctrl_joint_cb(self, msg: JointState):
        with self.state_lock:
            if len(msg.position) >= 7:
                self.ctrl_joint_positions = np.array(msg.position[:7], dtype=np.float32)

    def _ctrl_pose_cb(self, msg: PoseStamped):
        with self.state_lock:
            p, q = msg.pose.position, msg.pose.orientation
            self.ctrl_ee_pose = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w], dtype=np.float32)

    def get_state(self) -> dict:
        with self.state_lock:
            return {
                "cur_joint_positions": self.cur_joint_positions.tolist(),
                "cur_ee_pose": self.cur_ee_pose.tolist(),
                "ctrl_joint_positions": self.ctrl_joint_positions.tolist(),
                "ctrl_ee_pose": self.ctrl_ee_pose.tolist(),
            }

    def send_joint_command(self, positions: list):
        if len(positions) != 7:
            self.get_logger().error(f"Expected 7 joint positions, got {len(positions)}")
            return
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names
        msg.position = positions
        self.joint_cmd_pub.publish(msg)

    def send_pose_command(self, pose: list):
        if len(pose) != 7:
            self.get_logger().error(f"Expected 7 pose values, got {len(pose)}")
            return
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.pose.position.x = pose[0]
        msg.pose.position.y = pose[1]
        msg.pose.position.z = pose[2]
        msg.pose.orientation.x = pose[3]
        msg.pose.orientation.y = pose[4]
        msg.pose.orientation.z = pose[5]
        msg.pose.orientation.w = pose[6]
        self.pose_cmd_pub.publish(msg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="right_arm", help="Arm namespace")
    args = parser.parse_args()

    rclpy.init()
    node = ROS2BridgeNode(args.arm)

    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)

    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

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

                elif cmd_type == "joint_cmd":
                    node.send_joint_command(cmd.get("positions", []))
                    print(json.dumps({"type": "ok"}), flush=True)

                elif cmd_type == "pose_cmd":
                    node.send_pose_command(cmd.get("pose", []))
                    print(json.dumps({"type": "ok"}), flush=True)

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
        executor.shutdown()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
