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
Export IK-Computed Joint Angles to Parquet Files

Processes a LeRobot dataset and exports IK-computed joint angles to per-episode
parquet files. Does not create a new LeRobot dataset.

Usage:
    python tools/dataset/export_ik_to_parquet.py \
        --source-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle \
        --output-dir /home/ljw/VLA_DATA/ik_results \
        [--max-episodes 10]
"""

import argparse
import json
import logging
import shutil
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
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
            self.result = None
        elif received_json.get('code') != 0:
            self.result = None
        else:
            tar_joint = received_json.get('data', {}).get('tar_joint')
            if tar_joint and len(tar_joint) == 7:
                self.result = np.array(tar_joint, dtype=np.float32)
            else:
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

        json_data = {
            "hardware_type": "right_arm",
            "command": "getTarTeleopState",
            "tar_pose": tar_pose.tolist(),
            "cur_joint": cur_joint.tolist()
        }

        request = JSONService.Request()
        request.json_request = json.dumps(json_data)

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

        if not self.event.wait(timeout):
            logger.warning(f"IK service call timed out after {timeout}s")
            return None

        return self.result


def export_ik_to_parquet(
    source_path: str | Path,
    output_dir: str | Path,
    force: bool = False,
    max_episodes: int | None = None,
) -> None:
    """
    Export IK-computed joint angles to per-episode parquet files.

    Args:
        source_path: Path to source LeRobot dataset
        output_dir: Directory for output parquet files
        force: Overwrite existing output if True
        max_episodes: Maximum number of episodes to process (None = all)
    """
    source_path = Path(source_path)
    output_dir = Path(output_dir)

    # Handle existing output
    if output_dir.exists():
        if force:
            logger.info(f"Removing existing output: {output_dir}")
            shutil.rmtree(output_dir)
        else:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. Use --force to overwrite."
            )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize ROS2
    rclpy.init()
    node = rclpy.create_node('ik_parquet_exporter')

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

        total_frames = 0
        ik_success = 0
        ik_failed = 0
        total_ik_time = 0.0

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

            # Collect data for this episode
            episode_data = []

            for global_idx in range(ep_start, ep_end):
                frame = src_dataset[global_idx]

                # Extract current joint state and target pose
                cur_joint = frame["observation.state"][0:7].numpy()
                tar_pose = frame["action"][0:7].numpy()

                # Call IK service with timing
                start_time = time.time()
                tar_joint = ik_caller.call_sync(tar_pose, cur_joint, timeout=5.0)
                elapsed_time = time.time() - start_time
                total_ik_time += elapsed_time

                # Build row data
                frame_idx = global_idx - ep_start
                if tar_joint is not None:
                    row = {"frame_index": frame_idx}
                    for i, val in enumerate(tar_joint):
                        row[f"tar_joint_{i}"] = val
                    ik_success += 1
                    logger.info(f"Episode {ep_idx}, Frame {frame_idx}: IK success in {elapsed_time*1000:.2f}ms")
                else:
                    # Fill with zeros on failure
                    row = {"frame_index": frame_idx}
                    for i in range(7):
                        row[f"tar_joint_{i}"] = 0.0
                    ik_failed += 1
                    logger.warning(f"Episode {ep_idx}, Frame {frame_idx}: IK failed after {elapsed_time*1000:.2f}ms")

                episode_data.append(row)
                total_frames += 1

            # Save episode to parquet
            df = pd.DataFrame(episode_data)
            parquet_path = output_dir / f"episode_{ep_idx}.parquet"
            df.to_parquet(parquet_path, index=False)

        logger.info(f"Processed {total_frames} frames across {num_episodes} episodes")
        logger.info(f"IK success: {ik_success}, IK failed: {ik_failed}")
        logger.info(f"Total IK time: {total_ik_time:.2f}s, Average: {total_ik_time/total_frames*1000:.2f}ms per frame")
        logger.info(f"Output saved to: {output_dir}")

    finally:
        # Cleanup ROS2
        node.destroy_node()
        spin_thread.join(timeout=2.0)
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(
        description="Export IK-computed joint angles to per-episode parquet files"
    )
    parser.add_argument(
        "--source-path",
        type=str,
        required=True,
        help="Path to source LeRobot dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory for output parquet files",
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

    export_ik_to_parquet(
        source_path=args.source_path,
        output_dir=args.output_dir,
        force=args.force,
        max_episodes=args.max_episodes,
    )

    print(f"\nExport complete!")
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
