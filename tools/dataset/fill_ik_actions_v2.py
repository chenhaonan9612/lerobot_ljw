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
Fill IK-Computed Joint Angles in LeRobot Dataset (v2 - using modify_features)

Uses dataset_tools.modify_features() to efficiently fill action[8:15] with IK-computed
joint angles by calling a ROS2 service for each frame.

Usage:
    python tools/dataset/fill_ik_actions_v2.py \
        --source-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle \
        --output-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle_filled \
        --repo-id tianqirobotic/Pick_Water_Miracle_filled
"""

import argparse
import json
import logging
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import rclpy
from rclpy.client import Client
from rclpy.node import Node
from robot_msg.srv import JSONService

from lerobot.datasets.dataset_tools import modify_features
from lerobot.datasets.lerobot_dataset import LeRobotDataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IKServiceCaller:
    """Synchronous wrapper for async ROS2 IK service calls"""

    def __init__(self, client: Client):
        self.client = client
        self.result = None
        self.event = threading.Event()

    def _callback(self, received_json):
        if received_json is None or received_json.get('code') != 0:
            self.result = None
        else:
            tar_joint = received_json.get('data', {}).get('tar_joint')
            self.result = np.array(tar_joint, dtype=np.float32) if tar_joint and len(tar_joint) == 7 else None
        self.event.set()

    def call_sync(self, tar_pose: np.ndarray, cur_joint: np.ndarray, timeout: float = 5.0) -> Optional[np.ndarray]:
        self.result = None
        self.event.clear()

        request = JSONService.Request()
        request.json_request = json.dumps({
            "hardware_type": "right_arm",
            "command": "getTarTeleopState",
            "tar_pose": tar_pose.tolist(),
            "cur_joint": cur_joint.tolist()
        })

        future = self.client.call_async(request)

        def done_callback(fut):
            try:
                response = fut.result()
                received_json = json.loads(response.json_response) if response else None
                self._callback(received_json)
            except Exception as e:
                logger.error(f"IK callback error: {e}")
                self._callback(None)

        future.add_done_callback(done_callback)

        if not self.event.wait(timeout):
            logger.warning(f"IK service timeout after {timeout}s")
            return None

        return self.result


def create_action_computer(ik_caller: IKServiceCaller, src_dataset: LeRobotDataset):
    """Create a callable that computes new action values with IK-filled joint angles"""
    stats = {"success": 0, "failed": 0}

    # Pre-load all actions directly from parquet files (much faster)
    logger.info("Pre-loading all actions from parquet files")
    import pandas as pd
    from lerobot.datasets.utils import DATA_DIR

    all_actions = []
    data_dir = src_dataset.root / DATA_DIR
    parquet_files = sorted(data_dir.glob("*/*.parquet"))

    for parquet_file in parquet_files:
        df = pd.read_parquet(parquet_file)
        for _, row in df.iterrows():
            action = np.array(row["action"], dtype=np.float32)
            all_actions.append(action)

    logger.info(f"Loaded {len(all_actions)} actions")

    frame_counter = {"count": 0}

    def compute_action(frame_dict: dict, ep_idx: int, frame_idx: int) -> np.ndarray:
        # Use pre-loaded action
        action = all_actions[frame_counter["count"]].copy()
        frame_counter["count"] += 1

        cur_joint = np.array(frame_dict["observation.state"][0:7], dtype=np.float32)
        tar_pose = action[0:7]

        tar_joint = ik_caller.call_sync(tar_pose, cur_joint)

        if tar_joint is not None:
            action[8:15] = tar_joint
            stats["success"] += 1
        else:
            stats["failed"] += 1
            if stats["failed"] % 100 == 0:
                logger.warning(f"IK failed for {stats['failed']} frames so far")

        return action

    compute_action.stats = stats
    return compute_action


def fill_ik_actions(
    source_path: str | Path,
    output_path: str | Path,
    repo_id: str,
) -> LeRobotDataset:
    """Fill action[8:15] with IK-computed joint angles using modify_features"""
    source_path = Path(source_path)

    # Initialize ROS2
    rclpy.init()
    node = rclpy.create_node('ik_dataset_filler_v2')

    ik_client = node.create_client(JSONService, "/internal/json_command_service")
    if not ik_client.wait_for_service(timeout_sec=10.0):
        rclpy.shutdown()
        raise RuntimeError("IK service not available at /internal/json_command_service")

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    ik_caller = IKServiceCaller(ik_client)

    try:
        logger.info(f"Loading source dataset from {source_path}")
        src_dataset = LeRobotDataset(repo_id=source_path.name, root=source_path)

        action_computer = create_action_computer(ik_caller, src_dataset)

        logger.info(f"Processing dataset and filling action[8:15] with IK values")

        # Create new action feature info
        new_action_feature = src_dataset.meta.features["action"].copy()

        new_dataset = modify_features(
            dataset=src_dataset,
            add_features={
                "action_new": (action_computer, new_action_feature)
            },
            remove_features="action",
            output_dir=output_path,
            repo_id=repo_id,
        )

        # Rename action_new back to action
        logger.info("Renaming action_new to action")
        import pandas as pd
        from lerobot.datasets.utils import DEFAULT_DATA_PATH

        data_dir = new_dataset.root / "data"
        for parquet_file in sorted(data_dir.glob("*/*.parquet")):
            df = pd.read_parquet(parquet_file)
            df = df.rename(columns={"action_new": "action"})
            df.to_parquet(parquet_file, index=False)

        # Update features in info.json
        new_dataset.meta.features["action"] = new_dataset.meta.features.pop("action_new")
        from lerobot.datasets.utils import write_info
        write_info(new_dataset.meta.info, new_dataset.root)

        logger.info(f"IK success: {action_computer.stats['success']}, failed: {action_computer.stats['failed']}")
        logger.info(f"Created dataset with {new_dataset.meta.total_episodes} episodes, {new_dataset.meta.total_frames} frames")

        return new_dataset

    finally:
        node.destroy_node()
        spin_thread.join(timeout=2.0)
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Fill action[8:15] with IK-computed joint angles (v2)")
    parser.add_argument("--source-path", type=str, required=True, help="Path to source dataset")
    parser.add_argument("--output-path", type=str, required=True, help="Path for output dataset")
    parser.add_argument("--repo-id", type=str, required=True, help="Repository ID for new dataset")

    args = parser.parse_args()

    new_dataset = fill_ik_actions(
        source_path=args.source_path,
        output_path=args.output_path,
        repo_id=args.repo_id,
    )

    print(f"\nConversion complete!")
    print(f"Output: {args.output_path}")
    print(f"Episodes: {new_dataset.meta.total_episodes}")
    print(f"Frames: {new_dataset.meta.total_frames}")


if __name__ == "__main__":
    main()
