#!/usr/bin/env python
"""
ROS2 Subprocess Manager for LeRobot.

Manages communication with ROS2 bridge process via stdin/stdout JSON protocol.
"""

import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np


class ROS2SubprocessManager:
    """Manages ROS2 bridge subprocess communication."""

    def __init__(
        self,
        arm_namespace: str = "right_arm",
        ros2_setup_path: str = "/opt/ros/jazzy/setup.bash",
        python_cmd: str = "python3",
    ):
        self.arm_namespace = arm_namespace
        self.ros2_setup_path = ros2_setup_path
        self.python_cmd = python_cmd

        self.process: subprocess.Popen | None = None
        self.read_thread: threading.Thread | None = None
        self.running = False
        self.state_lock = threading.Lock()

        # State cache
        self.state_cache = {
            "cur_joint_positions": [0.0] * 7,
            "cur_ee_pose": [0.0] * 7,
            "ctrl_joint_positions": [0.0] * 7,
            "ctrl_ee_pose": [0.0] * 7,
        }

        # Bridge script path
        self.bridge_script = Path(__file__).parent / "ros2_bridge_node.py"

    def start(self, timeout: float = 10.0) -> bool:
        """Start ROS2 bridge process."""
        if self.process and self.process.poll() is None:
            return True

        cmd = f"source {self.ros2_setup_path} && {self.python_cmd} {self.bridge_script} --arm {self.arm_namespace}"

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
            try:
                self._send_raw({"type": "ping"})
                time.sleep(0.1)
                # Check if we got a pong (state will be updated by read thread)
                if self.is_alive():
                    return True
            except Exception:
                pass
            time.sleep(0.1)

        self.stop()
        raise RuntimeError("Failed to start ROS2 bridge process")

    def stop(self):
        """Stop ROS2 bridge process."""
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
                if response.get("type") == "state":
                    with self.state_lock:
                        self.state_cache = response.get("data", self.state_cache)

            except json.JSONDecodeError:
                pass
            except Exception:
                break

    def _send_raw(self, command: dict):
        """Send raw command to subprocess."""
        if not self.process or self.process.poll() is not None:
            raise RuntimeError("ROS2 bridge not running")

        self.process.stdin.write(json.dumps(command) + "\n")
        self.process.stdin.flush()

    def get_state(self) -> dict[str, np.ndarray]:
        """Get current robot state."""
        self._send_raw({"type": "get_state"})
        time.sleep(0.01)  # Brief wait for response

        with self.state_lock:
            return {
                "cur_joint_positions": np.array(self.state_cache["cur_joint_positions"], dtype=np.float32),
                "cur_ee_pose": np.array(self.state_cache["cur_ee_pose"], dtype=np.float32),
                "ctrl_joint_positions": np.array(self.state_cache["ctrl_joint_positions"], dtype=np.float32),
                "ctrl_ee_pose": np.array(self.state_cache["ctrl_ee_pose"], dtype=np.float32),
            }

    def send_joint_command(self, positions: np.ndarray | list):
        """Send joint position command."""
        if isinstance(positions, np.ndarray):
            positions = positions.tolist()
        self._send_raw({"type": "joint_cmd", "positions": positions})

    def send_pose_command(self, pose: np.ndarray | list):
        """Send end-effector pose command."""
        if isinstance(pose, np.ndarray):
            pose = pose.tolist()
        self._send_raw({"type": "pose_cmd", "pose": pose})

    def is_alive(self) -> bool:
        """Check if bridge process is running."""
        return self.process is not None and self.process.poll() is None
