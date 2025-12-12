#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Example script demonstrating how to use the Agilex Piper robotic arm with LeRobot.

This script shows:
1. How to configure the Piper robot
2. How to connect to the robot
3. How to read observations (joint positions and camera images)
4. How to send actions (target joint positions)
5. How to disconnect safely

Usage:
    python examples/13_use_piper_follower.py
"""

import time

from lerobot.cameras import OpenCVCameraConfig
from lerobot.robots.piper_follower import PiperFollower, PiperRobotConfig


def main():
    # Configure the Piper robot
    config = PiperRobotConfig(
        id="piper_default",
        port="can0",  # CAN interface name
        disable_torque_on_disconnect=True,
        max_relative_target=None,  # No safety limit (use with caution!)
        cameras={
            "cam_one": OpenCVCameraConfig(
                camera_index=0,
                fps=30,
                width=640,
                height=480,
            ),
            # Add more cameras as needed
            # "cam_two": OpenCVCameraConfig(
            #     camera_index=2,
            #     fps=30,
            #     width=640,
            #     height=480,
            # ),
        },
    )

    # Create robot instance
    print("Creating Piper robot instance...")
    robot = PiperFollower(config)

    # Print robot features
    print("\nRobot observation features:")
    for key, value in robot.observation_features.items():
        print(f"  {key}: {value}")

    print("\nRobot action features:")
    for key, value in robot.action_features.items():
        print(f"  {key}: {value}")

    # Connect to the robot
    print("\nConnecting to robot...")
    robot.connect(calibrate=True)
    print("Robot connected!")

    try:
        # Read current observation
        print("\nReading observation...")
        obs = robot.get_observation()
        
        print("\nCurrent joint positions:")
        for key, value in obs.items():
            if key.endswith(".pos"):
                print(f"  {key}: {value:.4f}")

        # Example: Send a simple action (move slightly from current position)
        print("\nSending action...")
        action = {}
        for key, value in obs.items():
            if key.endswith(".pos"):
                # Small movement: add 0.1 radians to each joint (except gripper)
                if "gripper" not in key:
                    action[key] = value + 0.05
                else:
                    action[key] = value  # Keep gripper position

        sent_action = robot.send_action(action)
        print("Action sent!")
        
        # Wait for movement to complete
        time.sleep(2)

        # Read observation again
        print("\nReading observation after action...")
        obs = robot.get_observation()
        
        print("\nNew joint positions:")
        for key, value in obs.items():
            if key.endswith(".pos"):
                print(f"  {key}: {value:.4f}")

    finally:
        # Always disconnect safely
        print("\nDisconnecting robot...")
        robot.disconnect()
        print("Robot disconnected!")


if __name__ == "__main__":
    main()
