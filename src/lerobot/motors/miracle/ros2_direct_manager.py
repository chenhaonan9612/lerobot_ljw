#!/usr/bin/env python
"""
ROS2 Direct Manager for MiracleRobot.

直接在当前 Python 环境中使用 ROS2，无需子进程通信。
适用于 ROS2 和 Python 版本已适配的服务器环境。

使用方法:
    from lerobot.motors.miracle.ros2_direct_manager import ROS2DirectManager

    manager = ROS2DirectManager(arm_namespace="right_arm")
    manager.start()

    # 获取状态
    state = manager.get_state()

    # 发送位姿命令
    manager.send_pose_command([0.3, -0.2, 0.8, 0.5, 0.5, 0.5, 0.5])

    # 发送手部命令
    manager.send_hand_command(6)  # open

    # 发送关节命令
    manager.send_joint_command([0, 0, 0, 0, 0, 0, 0])

    manager.stop()
"""

import json
import logging
import threading
import time
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Lazy import ROS2 dependencies - stored as Any to avoid type checker issues
rclpy: Any = None
Node: Any = None
PoseStamped: Any = None
JointState: Any = None
Int32Msg: Any = None
BoolMsg: Any = None
MotionJoints: Any = None
JSONService: Any = None


def _import_ros2():
    """Lazy import ROS2 dependencies."""
    global rclpy, Node, PoseStamped, JointState, Int32Msg, BoolMsg, MotionJoints, JSONService

    if rclpy is not None:
        return

    import rclpy as _rclpy
    from rclpy.node import Node as _Node
    from geometry_msgs.msg import PoseStamped as _PoseStamped
    from sensor_msgs.msg import JointState as _JointState
    from std_msgs.msg import Int32 as _Int32Msg
    from std_msgs.msg import Bool as _BoolMsg
    from robot_msg.srv import MotionJoints as _MotionJoints
    from robot_msg.srv import JSONService as _JSONService

    rclpy = _rclpy
    Node = _Node
    PoseStamped = _PoseStamped
    JointState = _JointState
    Int32Msg = _Int32Msg
    BoolMsg = _BoolMsg
    MotionJoints = _MotionJoints
    JSONService = _JSONService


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


class ROS2DirectNode:
    """ROS2 Node for direct MiracleRobot communication (without subprocess)."""

    def __init__(self, arm_namespace: str):
        _import_ros2()

        self.arm_namespace = arm_namespace
        self.joint_names = get_joint_names(arm_namespace)
        self.hand_namespace = "right_hand" if arm_namespace == "right_arm" else "left_hand"

        # State storage (updated by subscribers)
        self._state_lock = threading.Lock()
        self._cur_joint_positions = [0.0] * 7
        self._control_joint_positions = [0.0] * 7
        self._cur_ee_pose = [0.273367, -0.244208, 0.892534, 0.513666, 0.492683, 0.505794, 0.487426]
        self._cur_hand_joint = [0.0] * 7
        self._cur_grasp_type = 0
        self._pose_received = False

        # ROS2 node
        self._node = None
        self._initialized = False

    def initialize(self):
        """Initialize ROS2 node and create publishers/subscribers."""
        if self._initialized:
            return

        _import_ros2()

        # Create node
        self._node = rclpy.create_node("miracle_robot_ros2_direct")

        # ---------- Publishers ----------
        self.pos_publisher = self._node.create_publisher(
            PoseStamped,
            f'/{self.arm_namespace}/teleoperation/cmd_pos',
            RELIABLE_QOS
        )

        self.joint_publisher = self._node.create_publisher(
            JointState,
            f'/{self.arm_namespace}/teleoperation/cmd_joint',
            RELIABLE_QOS
        )

        self.get_state_publisher = self._node.create_publisher(
            BoolMsg,
            f'/{self.arm_namespace}/teleoperation/cmd_get_state',
            RELIABLE_QOS
        )

        self.set_state_publisher = self._node.create_publisher(
            BoolMsg,
            f'/{self.arm_namespace}/teleoperation/cmd_set_state',
            RELIABLE_QOS
        )

        # ---------- Service Client for Hand ----------
        self.hand_service = "/motion/srv/set_hand_joints_angles"
        self.hand_client = self._node.create_client(MotionJoints, self.hand_service)

        # ---------- Service Client for JSON Commands ----------
        self.json_service = "/internal/json_command_service"
        self.json_client = self._node.create_client(JSONService, self.json_service)

        # ---------- Subscribers ----------
        self._node.create_subscription(
            JointState,
            f'/{self.arm_namespace}/teleoperation/cur_joint_states',
            self._cur_joint_cb,
            SENSOR_QOS
        )

        self._node.create_subscription(
            JointState,
            f'/{self.arm_namespace}/teleoperation/control_joint_states',
            self._ctrl_joint_cb,
            SENSOR_QOS
        )

        self._node.create_subscription(
            PoseStamped,
            f'/{self.arm_namespace}/teleoperation/cur_pose',
            self._cur_pose_cb,
            SENSOR_QOS
        )

        self._node.create_subscription(
            JointState,
            f'/{self.hand_namespace}/teleoperation/cur_joint_states',
            self._cur_hand_joint_cb,
            SENSOR_QOS
        )

        self._node.create_subscription(
            Int32Msg,
            f'/{self.hand_namespace}/teleoperation/cur_grasp_type',
            self._cur_grasp_type_cb,
            SENSOR_QOS
        )

        self._initialized = True
        logger.info(f"ROS2 direct node initialized for {self.arm_namespace}")

    def destroy(self):
        """Destroy ROS2 node."""
        if self._node:
            self._node.destroy_node()
            self._node = None
        self._initialized = False

    @property
    def node(self):
        """Get underlying ROS2 node."""
        return self._node

    # ---------- Subscriber Callbacks ----------
    def _cur_joint_cb(self, msg):
        with self._state_lock:
            positions = list(msg.position)
            self._cur_joint_positions = positions[:7] if len(positions) >= 7 else positions + [0.0] * (7 - len(positions))

    def _ctrl_joint_cb(self, msg):
        with self._state_lock:
            positions = list(msg.position)
            self._control_joint_positions = positions[:7] if len(positions) >= 7 else positions + [0.0] * (7 - len(positions))

    def _cur_pose_cb(self, msg):
        p = msg.pose.position
        q = msg.pose.orientation
        with self._state_lock:
            self._cur_ee_pose = [p.x, p.y, p.z, q.x, q.y, q.z, q.w]
            self._pose_received = True

    def _cur_hand_joint_cb(self, msg):
        with self._state_lock:
            positions = list(msg.position)
            self._cur_hand_joint = positions[:7] if len(positions) >= 7 else positions + [0.0] * (7 - len(positions))

    def _cur_grasp_type_cb(self, msg):
        with self._state_lock:
            self._cur_grasp_type = msg.data

    # ---------- Public Methods ----------
    def request_state(self):
        """Request current state by publishing to cmd_get_state."""
        msg = BoolMsg()
        msg.data = True
        self.get_state_publisher.publish(msg)

    def get_state_snapshot(self) -> dict:
        """Get current cached state without requesting new data."""
        with self._state_lock:
            return {
                "cur_grasp_type": self._cur_grasp_type,
                "cur_joint_positions": self._cur_joint_positions.copy(),
                "cur_ee_pose": self._cur_ee_pose.copy(),
                "cur_hand_joint": self._cur_hand_joint.copy(),
                "control_joint": self._control_joint_positions.copy(),
            }

    def send_pose_command(self, pose: list):
        """Send pose command via Topic."""
        if len(pose) != 7:
            logger.error(f"Expected 7 pose values, got {len(pose)}")
            return

        msg = PoseStamped()
        msg.header.stamp = self._node.get_clock().now().to_msg()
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

    def send_joint_command(self, joint_positions: list) -> bool:
        """Send joint command via Topic."""
        if len(joint_positions) != 7:
            logger.error(f"Expected 7 joint values, got {len(joint_positions)}")
            return False

        msg = JointState()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.name = self.joint_names
        msg.position = [float(p) for p in joint_positions]

        self.joint_publisher.publish(msg)

        # Send set_state command to apply the joint positions
        set_msg = BoolMsg()
        set_msg.data = False
        self.set_state_publisher.publish(set_msg)

        logger.debug(f"Sent joint command: {joint_positions}")
        return True

    def send_hand_command(self, grasp_type: int) -> bool:
        """Send hand grasp command via ROS2 MotionJoints service."""
        if grasp_type not in GRASP_TYPE_NAMES:
            logger.warning(f"Invalid grasp_type: {grasp_type}")
            return False

        if not self.hand_client.wait_for_service(timeout_sec=2.0):
            logger.warning("Hand service not available")
            return False

        json_data = {
            "hardware_type": self.hand_namespace,
            "grasp_type": GRASP_TYPE_NAMES[grasp_type],
        }

        request = MotionJoints.Request()
        request.json_request = json.dumps(json_data)

        future = self.hand_client.call_async(request)
        rclpy.spin_until_future_complete(self._node, future, timeout_sec=2.0)

        result = future.result()
        if result is not None:
            try:
                response = json.loads(result.json_response)
                success = response.get("code") == 0
                logger.info(f"Hand command {GRASP_TYPE_NAMES[grasp_type]}: {'success' if success else 'failed'}")
                return success
            except json.JSONDecodeError as e:
                logger.error(f"JSON decode error: {e}")

        return False

    def send_hand_state(self, joint_angles: list, speed: list | None = None, torque_limit: list | None = None) -> bool:
        """Send hand joint angles via ROS2 JSONService."""
        if not self._initialized or self._node is None:
            logger.warning("ROS2 node not initialized")
            return False

        if speed is None:
            speed = [200, 255, 200, 200, 200, 200, 200]
        if torque_limit is None:
            torque_limit = [80, 80, 80, 80, 80, 80, 80]

        if not self.json_client.wait_for_service(timeout_sec=2.0):
            logger.warning("JSON command service not available")
            return False

        json_data = {
            "hardware_type": self.hand_namespace,
            "command": "set_hand_joint_angles",
            "parameters": {
                "joint_angles": joint_angles,
                "speed": speed,
                "torque_limit": torque_limit,
                "embodiment": True
            }
        }

        try:
            request = JSONService.Request()
            request.json_request = json.dumps(json_data)

            future = self.json_client.call_async(request)
            rclpy.spin_until_future_complete(self._node, future, timeout_sec=2.0)

            result = future.result()
            if result is not None:
                response = json.loads(result.json_response)
                success = response.get("code") == 0
                logger.info(f"Hand state command: {'success' if success else 'failed'}")
                return success
        except Exception as e:
            logger.error(f"Hand state command failed: {e}")

        return False


class ROS2DirectManager:
    """
    Manager for direct ROS2 communication without subprocess.

    与 ROS2TopicManager 接口兼容，但直接在当前 Python 环境中运行 ROS2。
    """

    def __init__(self, arm_namespace: str = "right_arm"):
        self.arm_namespace = arm_namespace
        self._node: ROS2DirectNode | None = None
        self._spin_thread: threading.Thread | None = None
        self._running = False
        self._rclpy_initialized = False

    def start(self, timeout: float = 10.0) -> bool:
        """Start ROS2 direct communication."""
        if self._running:
            return True

        _import_ros2()

        # Initialize rclpy if not already done
        if not rclpy.ok():
            rclpy.init()
            self._rclpy_initialized = True

        # Create and initialize node
        self._node = ROS2DirectNode(self.arm_namespace)
        self._node.initialize()

        # Start spin thread
        self._running = True
        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._spin_thread.start()

        # Wait for connection (check if we receive pose data)
        start_time = time.time()
        while time.time() - start_time < timeout:
            self._node.request_state()
            time.sleep(0.1)
            with self._node._state_lock:
                if self._node._pose_received:
                    logger.info("ROS2 direct manager connected successfully")
                    return True

        logger.warning("ROS2 direct manager started but no pose data received yet")
        return True  # Still return True as the node is running

    def stop(self):
        """Stop ROS2 direct communication."""
        self._running = False

        if self._spin_thread:
            self._spin_thread.join(timeout=2)
            self._spin_thread = None

        if self._node:
            self._node.destroy()
            self._node = None

        if self._rclpy_initialized and rclpy.ok():
            rclpy.shutdown()
            self._rclpy_initialized = False

    def _spin_loop(self):
        """Background thread for spinning ROS2 node."""
        while self._running and self._node and self._node.node:
            try:
                rclpy.spin_once(self._node.node, timeout_sec=0.01)
            except Exception as e:
                if self._running:
                    logger.error(f"Spin error: {e}")
                break

    def get_state(self) -> dict[str, Any]:
        """Get current robot state."""
        if not self._node:
            return self._empty_state()

        # Request fresh state
        self._node.request_state()

        # Give some time for callbacks to process
        time.sleep(0.01)

        state = self._node.get_state_snapshot()
        return {
            "cur_grasp_type": state["cur_grasp_type"],
            "cur_joint_positions": np.array(state["cur_joint_positions"], dtype=np.float32),
            "cur_ee_pose": np.array(state["cur_ee_pose"], dtype=np.float32),
            "cur_hand_joint": np.array(state["cur_hand_joint"], dtype=np.float32),
            "control_joint": np.array(state["control_joint"], dtype=np.float32),
        }

    def send_pose_command(self, pose: np.ndarray | list) -> dict[str, np.ndarray]:
        """Send pose command and return control_joint (fire and forget)."""
        if not self._node:
            return {"control_joint": np.zeros(7, dtype=np.float32)}

        if isinstance(pose, np.ndarray):
            pose = pose.tolist()

        self._node.send_pose_command(pose)
        #TODO:self._node.send_pose_command(pose)可以返回control_joint，把这个等待返回改成异步，数据放到一个独立的缓存里面或者文件里面，数据采完后再额外用一个脚本将额外存的control_joint放到数据集里面。
        #ros2需要返回control_pose和control_joint，control_pose用于确认control_joint
        return {"control_joint": np.zeros(7, dtype=np.float32)}

    def send_joint_command(self, joint_positions: np.ndarray | list) -> bool:
        """Send joint command."""
        if not self._node:
            return False

        if isinstance(joint_positions, np.ndarray):
            joint_positions = joint_positions.tolist()

        return self._node.send_joint_command(joint_positions)

    def send_hand_command(self, grasp_type: int) -> bool:
        """Send hand grasp command (fire and forget for compatibility)."""
        if not self._node:
            return False

        # Run in background thread to avoid blocking
        def _send():
            self._node.send_hand_command(grasp_type)

        threading.Thread(target=_send, daemon=True).start()
        return True

    def send_hand_state(self, joint_angles: list, speed: list | None = None, torque_limit: list | None = None) -> bool:
        """Send hand joint angles (fire and forget for compatibility)."""
        if not self._node:
            return False

        # Run in background thread to avoid blocking
        def _send():
            self._node.send_hand_state(joint_angles, speed, torque_limit)

        threading.Thread(target=_send, daemon=True).start()
        return True

    def is_alive(self) -> bool:
        """Check if manager is running."""
        return self._running and self._node is not None

    def _empty_state(self) -> dict[str, Any]:
        """Return empty state dict."""
        return {
            "cur_grasp_type": 0,
            "cur_joint_positions": np.zeros(7, dtype=np.float32),
            "cur_ee_pose": np.zeros(7, dtype=np.float32),
            "cur_hand_joint": np.zeros(7, dtype=np.float32),
            "control_joint": np.zeros(7, dtype=np.float32),
        }
