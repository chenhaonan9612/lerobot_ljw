#!/usr/bin/env python3
"""
ROS2 Topic Bridge Node for MiracleRobot.

This script runs in ROS2's Python environment and communicates with
LeRobot (Python 3.10) via stdin/stdout JSON protocol.

Uses ROS2 Topics (Publisher/Subscriber) for communication, similar to
new_teleoperate_test2.py pattern.

================================================================================
单独运行说明 (Standalone Usage)
================================================================================

1. 启动 ROS2 环境:
   $ source /opt/ros/jazzy/setup.bash
   $ source ~/ros2_ws/install/setup.bash  # 如果有自定义消息包

2. 运行 bridge:
   $ python3 /home/ljw/projects/lerobotpiper/src/lerobot/motors/miracle/ros2_topic_bridge.py --arm right_arm

3. 通过 stdin 发送 JSON 命令 (每行一个):

   # 获取机器人状态
   {"type": "get_state"}

   # 发送末端位姿命令 [x, y, z, qx, qy, qz, qw]
   {"type": "pose_cmd", "pose": [0.273367, -0.244208, 0.892534, 0.513666, 0.492683, 0.505794, 0.487426]}

   # 发送关节角命令 [j1, j2, j3, j4, j5, j6, j7] (弧度)
   {"type": "joint_cmd", "joint_positions": [0,0,0,0,0,0,0]}

   # 发送手部抓取命令 (grasp_type: 1-6)
   #   1: move_thumb   - 移动拇指
   #   2: bottle       - 抓瓶子
   #   3: biscuit_box  - 抓饼干盒
   #   4: non_inflatable_snack_bags - 抓非充气零食袋
   #   5: inflatable_snack_bag      - 抓充气零食袋
   #   6: open         - 张开手
   {"type": "hand_cmd", "grasp_type": 6}

   # 测试连接
   {"type": "ping"}

   # 关闭 bridge
   {"type": "shutdown"}

4. 响应格式:
   - get_state 响应:
     {"type": "state", "data": {"cur_grasp_type": 0, "cur_joint_positions": [...], ...}}

   - pose_cmd 响应:
     {"type": "pose_response", "control_joint": [j1, j2, j3, j4, j5, j6, j7]}

   - joint_cmd 响应:
     {"type": "joint_response", "success": true}

   - hand_cmd 响应:
     {"type": "hand_response", "success": true}

   - ping 响应:
     {"type": "pong"}

5. 快速测试示例:
   $ source /opt/ros/jazzy/setup.bash
   $ echo '{"type": "ping"}' | python3 ros2_topic_bridge.py --arm right_arm

   # 交互模式测试
   $ python3 ros2_topic_bridge.py --arm right_arm
   {"type": "get_state"}
   {"type": "pose_cmd", "pose": [0.3, -0.2, 0.8, 0.5, 0.5, 0.5, 0.5]}
   {"type": "hand_cmd", "grasp_type": 6}

================================================================================
ROS2 Topics
================================================================================

Publishers (发布):
  /{arm}/teleoperation/cmd_pos          - PoseStamped  - 目标末端位姿
  /{arm}/teleoperation/cmd_joint        - JointState   - 目标关节角
  /{arm}/teleoperation/cmd_get_state    - Bool         - 请求状态
  /{arm}/teleoperation/cmd_set_state    - Bool         - 应用位姿/关节

Subscribers (订阅):
  /{arm}/teleoperation/cur_joint_states     - JointState  - 当前关节位置
  /{arm}/teleoperation/control_joint_states - JointState  - IK计算的目标关节
  /{arm}/teleoperation/cur_pose             - PoseStamped - 当前末端位姿
  /{hand}/teleoperation/cur_joint_states    - JointState  - 手部关节位置
  /{hand}/teleoperation/cur_grasp_type      - Int32       - 当前抓取类型

Service Client (服务调用):
  /motion/srv/set_hand_joints_angles        - MotionJoints - 手部抓取控制

其中 {arm} = right_arm 或 left_arm, {hand} = right_hand 或 left_hand

================================================================================
"""

import json
import sys
import argparse
import threading

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32 as Int32Msg
from std_msgs.msg import Bool as BoolMsg
from robot_msg.srv import MotionJoints


# QoS depth for publishers and subscribers
RELIABLE_QOS = 1
SENSOR_QOS = 1

# 抓取类型映射 (与 HandGraspType 枚举对应)
GRASP_TYPE_NAMES = {
    1: "move_thumb",
    2: "bottle",
    3: "biscuit_box",
    4: "non_inflatable_snack_bags",
    5: "inflatable_snack_bag",
    6: "open",
}

def get_joint_names(arm_namespace: str) -> list[str]:
    """Generate joint names based on arm namespace."""
    return [f"{arm_namespace}_joint{i}" for i in range(1, 8)]


class ROS2TopicBridgeNode(Node):
    """ROS2 Topic bridge node for MiracleRobot communication."""

    def __init__(self, arm_namespace: str):
        super().__init__("miracle_robot_ros2_topic_bridge")
        self.arm_namespace = arm_namespace
        self.joint_names = get_joint_names(arm_namespace)

        # Determine hand namespace
        self.hand_namespace = "right_hand" if arm_namespace == "right_arm" else "left_hand"

        # State storage (updated by subscribers)
        self._state_lock = threading.Lock()
        self._cur_joint_positions = [0.0] * 7
        self._control_joint_positions = [0.0] * 7
        # EE pose: [x, y, z, qx, qy, qz, qw] - use valid unit quaternion [0.273367, -0.244208, 0.892534, 0.513666, 0.492683, 0.505794, 0.487426]
        self._cur_ee_pose = [0.273367, -0.244208, 0.892534, 0.513666, 0.492683, 0.505794, 0.487426]
        self._cur_hand_joint = [0.0] * 7
        self._cur_grasp_type = 0
        self._pose_received = False  # Flag to track if we've received valid pose data

        # ---------- Publishers ----------
        # Send target arm pose
        self.pos_publisher = self.create_publisher(
            PoseStamped,
            f'/{arm_namespace}/teleoperation/cmd_pos',
            RELIABLE_QOS
        )

        # Send target joint positions
        self.joint_publisher = self.create_publisher(
            JointState,
            f'/{arm_namespace}/teleoperation/cmd_joint',
            RELIABLE_QOS
        )

        # Request arm state
        self.get_state_publisher = self.create_publisher(
            BoolMsg,
            f'/{arm_namespace}/teleoperation/cmd_get_state',
            RELIABLE_QOS
        )

        # Set arm state command
        self.set_state_publisher = self.create_publisher(
            BoolMsg,
            f'/{arm_namespace}/teleoperation/cmd_set_state',
            RELIABLE_QOS
        )

        # ---------- Service Client for Hand ----------
        self.hand_service = "/motion/srv/set_hand_joints_angles"
        self.hand_client = self.create_client(MotionJoints, self.hand_service)

        # ---------- Subscribers ----------
        # Current arm joint states
        self.create_subscription(
            JointState,
            f'/{arm_namespace}/teleoperation/cur_joint_states',
            self._cur_joint_cb,
            SENSOR_QOS
        )

        # Control joint states (target joint positions from IK)
        self.create_subscription(
            JointState,
            f'/{arm_namespace}/teleoperation/control_joint_states',
            self._ctrl_joint_cb,
            SENSOR_QOS
        )

        # Current arm pose
        self.create_subscription(
            PoseStamped,
            f'/{arm_namespace}/teleoperation/cur_pose',
            self._cur_pose_cb,
            SENSOR_QOS
        )

        # Current hand joint states
        self.create_subscription(
            JointState,
            f'/{self.hand_namespace}/teleoperation/cur_joint_states',
            self._cur_hand_joint_cb,
            SENSOR_QOS
        )

        # Current hand grasp type
        self.create_subscription(
            Int32Msg,
            f'/{self.hand_namespace}/teleoperation/cur_grasp_type',
            self._cur_grasp_type_cb,
            SENSOR_QOS
        )

        self.get_logger().info(f"Topic bridge ready for {arm_namespace}")
        self.get_logger().info(f"  Publishers: cmd_pos, cmd_get_state, cmd_set_state")
        self.get_logger().info(f"  Subscribers: cur_joint_states, control_joint_states, cur_pose, hand joints/grasp")
        self.get_logger().info(f"  Hand Service: {self.hand_service}")

    # ---------- Subscriber Callbacks ----------
    def _cur_joint_cb(self, msg: JointState):
        with self._state_lock:
            self._cur_joint_positions = list(msg.position[:7]) if len(msg.position) >= 7 else list(msg.position) + [0.0] * (7 - len(msg.position))

    def _ctrl_joint_cb(self, msg: JointState):
        with self._state_lock:
            self._control_joint_positions = list(msg.position[:7]) if len(msg.position) >= 7 else list(msg.position) + [0.0] * (7 - len(msg.position))

    def _cur_pose_cb(self, msg: PoseStamped):
        p = msg.pose.position
        q = msg.pose.orientation
        with self._state_lock:
            self._cur_ee_pose = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
            self._pose_received = True

    def _cur_hand_joint_cb(self, msg: JointState):
        with self._state_lock:
            self._cur_hand_joint = list(msg.position[:7]) if len(msg.position) >= 7 else list(msg.position) + [0.0] * (7 - len(msg.position))

    def _cur_grasp_type_cb(self, msg: Int32Msg):
        with self._state_lock:
            self._cur_grasp_type = msg.data

    # ---------- Public Methods ----------
    def request_state(self):
        """Request current state by publishing to cmd_get_state."""
        msg = BoolMsg()
        msg.data = True
        self.get_state_publisher.publish(msg)

    def get_state(self) -> dict:
        """Get cached robot state."""
        # First request fresh state
        self.request_state()

        # Spin to process incoming messages, wait for valid pose if not received yet
        max_attempts = 30 if not self._pose_received else 1
        for _ in range(max_attempts):
            rclpy.spin_once(self, timeout_sec=0.005)
            with self._state_lock:
                if self._pose_received:
                    break

        with self._state_lock:
            return {
                "cur_grasp_type": self._cur_grasp_type,
                "cur_joint_positions": self._cur_joint_positions.copy(),
                "cur_ee_pose": self._cur_ee_pose.copy(),
                "cur_hand_joint": self._cur_hand_joint.copy(),
                "control_joint": self._control_joint_positions.copy(),
            }

    def send_pose_command(self, pose: list) -> dict:
        """Send pose command via Topic and return control_joint."""
        if len(pose) != 7:
            self.get_logger().error(f"Expected 7 pose values, got {len(pose)}")
            return {"control_joint": [0.0] * 7}

        # Create and publish pose message
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'

        msg.pose.position.x = float(pose[0])
        msg.pose.position.y = float(pose[1])
        msg.pose.position.z = float(pose[2])

        msg.pose.orientation.x = float(pose[3])
        msg.pose.orientation.y = float(pose[4])
        msg.pose.orientation.z = float(pose[5])
        msg.pose.orientation.w = float(pose[6])

        self.pos_publisher.publish(msg)

        # Send set_state command to apply the pose
        set_msg = BoolMsg()
        set_msg.data = True
        self.set_state_publisher.publish(set_msg)

        # # Spin to get control_joint response
        # rclpy.spin_once(self, timeout_sec=0.1)

        # with self._state_lock:
        #     return {"control_joint": self._control_joint_positions.copy()}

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
            "hardware_type": self.hand_namespace,
            "grasp_type": GRASP_TYPE_NAMES[grasp_type],
        }
        self.get_logger().info(f"[send_hand_command] Sending request: {json_data}")

        request = MotionJoints.Request()
        request.json_request = json.dumps(json_data)

        future = self.hand_client.call_async(request)
        self.get_logger().info(f"[send_hand_command] Waiting for response...")
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)

        result = future.result()
        if result is not None:
            try:
                response = json.loads(result.json_response)
                self.get_logger().info(f"[send_hand_command] Response: {response}")
                success = response.get("code") == 0
                self.get_logger().info(f"Hand command {GRASP_TYPE_NAMES[grasp_type]}: {'success' if success else 'failed'}")
                return {"success": success}
            except json.JSONDecodeError as e:
                self.get_logger().error(f"[send_hand_command] JSON decode error: {e}")
        else:
            self.get_logger().warning(f"[send_hand_command] No result from future")

        return {"success": False}

    def send_joint_command(self, joint_positions: list) -> dict:
        """Send joint command via Topic.

        Args:
            joint_positions: List of 7 joint angles in radians

        Returns:
            dict with 'success' status
        """
        if len(joint_positions) != 7:
            self.get_logger().error(f"Expected 7 joint values, got {len(joint_positions)}")
            return {"success": False}

        # Create and publish joint state message
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names
        msg.position = [float(p) for p in joint_positions]

        self.joint_publisher.publish(msg)

        # Send set_state command to apply the joint positions
        set_msg = BoolMsg()
        set_msg.data = False
        self.set_state_publisher.publish(set_msg)

        self.get_logger().info(f"Sent joint command: {joint_positions}")
        return {"success": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="right_arm", help="Arm namespace")
    args = parser.parse_args()

    rclpy.init()
    node = ROS2TopicBridgeNode(args.arm)

    node.get_logger().info("Waiting for commands on stdin...")

    # Background thread for spinning
    spin_thread = threading.Thread(target=lambda: rclpy.spin(node), daemon=True)
    spin_thread.start()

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
                    node.send_pose_command(cmd.get("pose", []))
                    # print(json.dumps({
                    #     "type": "pose_response",
                    #     "control_joint": result["control_joint"],
                    # }), flush=True)

                elif cmd_type == "hand_cmd":
                    result = node.send_hand_command(cmd.get("grasp_type", 0))
                    print(json.dumps({
                        "type": "hand_response",
                        "success": result["success"],
                    }), flush=True)

                elif cmd_type == "joint_cmd":
                    result = node.send_joint_command(cmd.get("joint_positions", []))
                    print(json.dumps({
                        "type": "joint_response",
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
