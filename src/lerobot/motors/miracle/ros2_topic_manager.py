#!/usr/bin/env python
"""
ROS2 Topic Manager for MiracleRobot.

Manages communication with ROS2 Topic bridge process via stdin/stdout JSON protocol.
Uses Topic-based (Publisher/Subscriber) communication instead of Service-based.
"""

import json
import logging
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class ROS2TopicManager:
    """Manages ROS2 Topic bridge subprocess communication."""

    def __init__(
        self,
        arm_namespace: str = "right_arm",
        ros2_setup_path: str = "/opt/ros/jazzy/setup.bash",
        python_cmd: str = "/usr/bin/python3.12",
    ):
        self.arm_namespace = arm_namespace
        self.ros2_setup_path = ros2_setup_path
        self.python_cmd = python_cmd

        self.process: subprocess.Popen | None = None
        self.read_thread: threading.Thread | None = None
        self.running = False
        self.response_lock = threading.Lock()
        self.response_event = threading.Event()
        self.last_response: dict | None = None

        # Bridge script path - in the same directory
        self.bridge_script = Path(__file__).parent / "ros2_topic_bridge.py"

    def start(self, timeout: float = 10.0) -> bool:
        """Start ROS2 Topic bridge process."""
        if self.process and self.process.poll() is None:
            return True

        # Also source the workspace containing robot_msg
        ros2_ws_setup = Path(__file__).parent.parent.parent.parent.parent / "ros2" / "install" / "setup.bash"

        cmd = f"source {self.ros2_setup_path}"
        if ros2_ws_setup.exists():
            cmd += f" && source {ros2_ws_setup}"
        cmd += (
            f" && {self.python_cmd} {self.bridge_script} "
            f"--arm {self.arm_namespace}"
        )

        logger.info(f"Starting ROS2 topic bridge with command: {cmd}")

        self.process = subprocess.Popen(
            cmd,
            shell=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            executable="/bin/bash",
        )

        self.running = True
        self.read_thread = threading.Thread(target=self._read_loop, daemon=True)
        self.read_thread.start()

        # Wait for connection
        start_time = time.time()
        while time.time() - start_time < timeout:
            # Check if process died
            if self.process.poll() is not None:
                stderr = self.process.stderr.read() if self.process.stderr else ""
                logger.error(f"Bridge process died with code {self.process.returncode}")
                logger.error(f"Bridge stderr: {stderr}")
                break

            try:
                response = self._send_and_wait({"type": "ping"}, timeout=1.0)
                if response and response.get("type") == "pong":
                    logger.info("ROS2 topic bridge connected successfully")
                    return True
            except Exception as e:
                logger.debug(f"Ping failed: {e}")
            time.sleep(0.1)

        # Collect error info before stopping
        stderr = ""
        if self.process and self.process.stderr:
            stderr = self.process.stderr.read()

        self.stop()
        logger.error(f"Failed to start ROS2 topic bridge. stderr: {stderr}")
        raise RuntimeError(f"Failed to start ROS2 Topic bridge process. stderr: {stderr}")

    def stop(self):
        """Stop ROS2 Topic bridge process."""
        self.running = False

        if self.process:
            try:
                self._send_raw({"type": "shutdown"})
                self.process.terminate()
                self.process.wait(timeout=3)
            except Exception:
                if self.process:
                    self.process.kill()
            self.process = None

        if self.read_thread:
            self.read_thread.join(timeout=2)
            self.read_thread = None

    def _read_loop(self):
        """Background thread to read subprocess output."""
        while self.running and self.process and self.process.poll() is None:
            try:
                line = self.process.stdout.readline()
                if not line:
                    continue

                line = line.strip()
                if not line:
                    continue

                response = json.loads(line)
                with self.response_lock:
                    self.last_response = response
                    self.response_event.set()

            except json.JSONDecodeError:
                pass
            except Exception:
                break

    def _send_raw(self, command: dict):
        """Send raw command to subprocess."""
        if not self.process or self.process.poll() is not None:
            raise RuntimeError("ROS2 Topic bridge not running")

        self.process.stdin.write(json.dumps(command) + "\n")
        self.process.stdin.flush()

    def _send_and_wait(self, command: dict, timeout: float = 2.0) -> dict | None:
        """Send command and wait for response."""
        with self.response_lock:
            self.last_response = None
            self.response_event.clear()

        self._send_raw(command)

        if self.response_event.wait(timeout=timeout):
            with self.response_lock:
                return self.last_response
        return None

    def get_state(self) -> dict[str, np.ndarray]:
        """Get current robot state via ROS2 Topic."""
        response = self._send_and_wait({"type": "get_state"}, timeout=2.0)

        if response and response.get("type") == "state":
            data = response.get("data", {})
            return {
                "cur_grasp_type": data.get("cur_grasp_type", 0),
                "cur_joint_positions": np.array(data.get("cur_joint_positions", [0.0] * 7), dtype=np.float32),
                "cur_ee_pose": np.array(data.get("cur_ee_pose", [0.0] * 7), dtype=np.float32),
                "cur_hand_joint": np.array(data.get("cur_hand_joint", [0.0] * 7), dtype=np.float32),
                "control_joint": np.array(data.get("control_joint", [0.0] * 7), dtype=np.float32),
            }

        # Return zeros if no response
        return {
            "cur_grasp_type": 0,
            "cur_joint_positions": np.zeros(7, dtype=np.float32),
            "cur_ee_pose": np.zeros(7, dtype=np.float32),
            "cur_hand_joint": np.zeros(7, dtype=np.float32),
            "control_joint": np.zeros(7, dtype=np.float32),
        }

    def send_pose_command(self, pose: np.ndarray | list) -> dict[str, np.ndarray]:
        """
        Send pose command via ROS2 Topic and get control_joint back.

        Args:
            pose: EE pose [x, y, z, qx, qy, qz, qw]

        Returns:
            dict with 'control_joint' (7 joint positions from ROS2)
        """
        if isinstance(pose, np.ndarray):
            pose = pose.tolist()

        response = self._send_and_wait({"type": "pose_cmd", "pose": pose}, timeout=2.0)

        if response and response.get("type") == "pose_response":
            control_joint = response.get("control_joint", [0.0] * 7)
            return {
                "control_joint": np.array(control_joint, dtype=np.float32),
            }

        # Return zeros if no response
        return {
            "control_joint": np.zeros(7, dtype=np.float32),
        }

    def is_alive(self) -> bool:
        """Check if bridge process is running."""
        return self.process is not None and self.process.poll() is None

    def send_hand_command(self, grasp_type: int) -> bool:
        """Send hand grasp command via ROS2 Topic.

        Args:
            grasp_type: Grasp type (1-6), see HandGraspType enum

        Returns:
            True if command was successful
        """
        logger.info(f"[send_hand_command] grasp_type={grasp_type}")
        if grasp_type < 1 or grasp_type > 6:
            logger.warning(f"[send_hand_command] Invalid grasp_type: {grasp_type}")
            return False

        logger.info(f"[send_hand_command] Sending hand_cmd to bridge...")
        response = self._send_and_wait({"type": "hand_cmd", "grasp_type": grasp_type}, timeout=2.0)
        logger.info(f"[send_hand_command] Response: {response}")

        if response and response.get("type") == "hand_response":
            success = response.get("success", False)
            logger.info(f"[send_hand_command] Success: {success}")
            return success

        logger.warning(f"[send_hand_command] No valid response")
        return False

    def send_joint_command(self, joint_positions: np.ndarray | list) -> bool:
        """Send joint command via ROS2 Topic.

        Args:
            joint_positions: 7 joint angles in radians

        Returns:
            True if command was successful
        """
        if isinstance(joint_positions, np.ndarray):
            joint_positions = joint_positions.tolist()

        if len(joint_positions) != 7:
            logger.warning(f"[send_joint_command] Expected 7 joint values, got {len(joint_positions)}")
            return False

        logger.info(f"[send_joint_command] Sending joint_cmd to bridge...")
        response = self._send_and_wait({"type": "joint_cmd", "joint_positions": joint_positions}, timeout=2.0)
        logger.info(f"[send_joint_command] Response: {response}")

        if response and response.get("type") == "joint_response":
            success = response.get("success", False)
            logger.info(f"[send_joint_command] Success: {success}")
            return success

        logger.warning(f"[send_joint_command] No valid response")
        return False
