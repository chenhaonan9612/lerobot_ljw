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
Fill IK-Computed Joint Angles in LeRobot Dataset

Processes a LeRobot dataset and fills action[8:15] with IK-computed joint angles
by calling a ROS2 service for each frame.

Usage:
    python tools/dataset/fill_ik_actions.py \
        --source-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle \
        --output-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle_filled \
        --repo-id tianqirobotic/Pick_Water_Miracle_filled \
        [--force]
"""

import argparse
import json
import logging
import shutil
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import rclpy
from rclpy.client import Client
from rclpy.node import Node
from robot_msg.srv import JSONService
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IKServiceCaller:
    """Synchronous wrapper for async ROS2 IK service calls"""

    def __init__(self, client: Client, node: Node):
        self.client = client
        self.node = node
        self.result = None
        self.event = threading.Event()

    def _callback(self, received_json):
        """Callback for async service response"""
        if received_json is None:
            logger.warning("IK service call failed - received None")
            self.result = None
        elif received_json.get('code') != 0:
            logger.warning(f"IK service returned error code: {received_json.get('code')}")
            self.result = None
        else:
            tar_joint = received_json.get('data', {}).get('tar_joint')
            if tar_joint and len(tar_joint) == 7:
                self.result = np.array(tar_joint, dtype=np.float32)
            else:
                logger.warning(f"Invalid tar_joint in response: {tar_joint}")
                self.result = None
        self.event.set()

    def call_sync(self, tar_pose: np.ndarray, cur_joint: np.ndarray, timeout: float = 5.0) -> Optional[np.ndarray]:
        """
        Synchronously call IK service and wait for response.

        Args:
            tar_pose: Target pose [x, y, z, qx, qy, qz, qw] (7 values)
            cur_joint: Current joint angles (7 values)
            timeout: Max wait time in seconds

        Returns:
            Target joint angles (7 values) or None if failed
        """
        self.result = None
        self.event.clear()

        # Build request
        json_data = {
            "hardware_type": "right_arm",
            "command": "getTarTeleopState",
            "tar_pose": tar_pose.tolist(),
            "cur_joint": cur_joint.tolist()
        }

        request = JSONService.Request()
        request.json_request = json.dumps(json_data)

        # Call async with callback
        future = self.client.call_async(request)

        def done_callback(fut):
            try:
                response = fut.result()
                if response is None:
                    self._callback(None)
                else:
                    received_json = json.loads(response.json_response)
                    self._callback(received_json)
            except Exception as e:
                logger.error(f"Error in IK callback: {e}")
                self._callback(None)

        future.add_done_callback(done_callback)

        # Wait for response
        if not self.event.wait(timeout):
            logger.warning(f"IK service call timed out after {timeout}s")
            return None

        return self.result


def fill_ik_actions(
    source_path: str | Path,
    output_path: str | Path,
    repo_id: str,
    force: bool = False,
    max_episodes: int | None = None,
) -> LeRobotDataset:
    """
    Fill action[8:15] with IK-computed joint angles.

    Args:
        source_path: Path to source dataset
        output_path: Path for output dataset
        repo_id: Repository ID for new dataset
        force: Overwrite existing output if True
        max_episodes: Maximum number of episodes to process (None = all episodes)

    Returns:
        Newly created LeRobotDataset with IK-filled actions
    """
    source_path = Path(source_path)
    output_path = Path(output_path)

    # Handle existing output
    if output_path.exists():
        if force:
            logger.info(f"Removing existing output: {output_path}")
            shutil.rmtree(output_path)
        else:
            raise FileExistsError(
                f"Output directory already exists: {output_path}. Use --force to overwrite."
            )

    # Initialize ROS2
    rclpy.init()
    node = rclpy.create_node('ik_dataset_filler')

    # Create IK service client
    ik_client = node.create_client(JSONService, "/internal/json_command_service")

    if not ik_client.wait_for_service(timeout_sec=10.0):
        logger.error("IK service not available")
        rclpy.shutdown()
        raise RuntimeError("IK service not available at /internal/json_command_service")

    # Start ROS2 spin thread
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    # Create IK caller
    ik_caller = IKServiceCaller(ik_client, node)

    try:
        # Load source dataset
        logger.info(f"Loading source dataset from {source_path}")
        src_dataset = LeRobotDataset(repo_id=source_path.name, root=source_path)

        # Create output dataset
        logger.info(f"Creating output dataset at {output_path}")
        dst_dataset = LeRobotDataset.create(
            repo_id=repo_id,
            fps=src_dataset.fps,
            features=src_dataset.meta.features,
            robot_type=src_dataset.meta.robot_type,
            root=output_path,
            use_videos=len(src_dataset.meta.video_keys) > 0,
        )

        total_frames = 0
        ik_success = 0
        ik_failed = 0

        # Determine number of episodes to process
        num_episodes = src_dataset.meta.total_episodes
        if max_episodes is not None:
            num_episodes = min(max_episodes, num_episodes)
            logger.info(f"Processing first {num_episodes} episodes (out of {src_dataset.meta.total_episodes} total)")

        # Process each episode
        for ep_idx in tqdm(range(num_episodes), desc="Processing episodes"):
            ep_info = src_dataset.meta.episodes[ep_idx]
            ep_start = ep_info["dataset_from_index"]
            ep_end = ep_info["dataset_to_index"]
            ep_length = ep_end - ep_start

            if ep_length == 0:
                continue

            # Process each frame in episode
            for global_idx in range(ep_start, ep_end):
                frame = src_dataset[global_idx]

                # Extract current joint state and target pose
                cur_joint = frame["observation.state"][0:7].numpy()
                tar_pose = frame["action"][0:7].numpy()

                # Call IK service
                tar_joint = ik_caller.call_sync(tar_pose, cur_joint, timeout=5.0)

                # Build frame dict
                frame_dict = {}

                # Get task
                task_idx = frame.get("task_index", 0)
                if hasattr(task_idx, 'item'):
                    task_idx = task_idx.item()
                if src_dataset.meta.tasks is not None and len(src_dataset.meta.tasks) > 0:
                    task = src_dataset.meta.tasks.index[task_idx]
                else:
                    task = ""
                frame_dict["task"] = task

                # Copy all features
                for key in src_dataset.meta.features:
                    if key in ["frame_index", "episode_index", "index", "task_index", "timestamp"]:
                        continue

                    if key in frame:
                        value = frame[key]
                        if hasattr(value, 'numpy'):
                            value = value.numpy()

                        # Handle action specially - fill indices 8:15
                        if key == "action":
                            value = value.copy()
                            if tar_joint is not None:
                                value[8:15] = tar_joint
                                ik_success += 1
                            else:
                                logger.warning(f"IK failed for frame {global_idx}, keeping original action[8:15]")
                                ik_failed += 1

                        # Transpose images
                        feat_type = src_dataset.meta.features[key].get("dtype", "")
                        if feat_type in ["image", "video"] and value.ndim == 3:
                            value = np.transpose(value, (1, 2, 0))

                        frame_dict[key] = value

                dst_dataset.add_frame(frame_dict)
                total_frames += 1

            # Save episode
            dst_dataset.save_episode()

        # Finalize dataset
        dst_dataset.finalize()

        logger.info(f"Processed {total_frames} frames")
        logger.info(f"IK success: {ik_success}, IK failed: {ik_failed}")

        # Reload final dataset
        final_dataset = LeRobotDataset(repo_id=repo_id, root=output_path)
        logger.info(f"Created dataset with {final_dataset.meta.total_episodes} episodes")
        logger.info(f"Total frames: {final_dataset.meta.total_frames}")

        return final_dataset

    finally:
        # Cleanup ROS2
        node.destroy_node()
        spin_thread.join(timeout=2.0)
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(
        description="Fill action[8:15] with IK-computed joint angles"
    )
    parser.add_argument(
        "--source-path",
        type=str,
        required=True,
        help="Path to source dataset",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        required=True,
        help="Path for output dataset",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Repository ID for new dataset",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite output if exists",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Maximum number of episodes to process (default: all)",
    )

    args = parser.parse_args()

    new_dataset = fill_ik_actions(
        source_path=args.source_path,
        output_path=args.output_path,
        repo_id=args.repo_id,
        force=args.force,
        max_episodes=args.max_episodes,
    )

    print(f"\nConversion complete!")
    print(f"Output: {args.output_path}")
    print(f"Episodes: {new_dataset.meta.total_episodes}")
    print(f"Frames: {new_dataset.meta.total_frames}")


if __name__ == "__main__":
    main()
