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
Filter Static Frames from Dataset

This script removes static frames from a LeRobotDataset where the action
change between consecutive frames is below a threshold.

A frame is considered static if:
    max(abs(action[i+1] - action[i])) < threshold

Uses LeRobotDataset.create() + add_frame() + save_episode() API to properly
rebuild the dataset with all metadata automatically computed.

Usage:
    python tools/dataset/filter_static_frames.py \
        --source-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle \
        --output-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle_filtered_static \
        --repo-id tianqirobotic/Pick_Water_Miracle \
        --threshold 1e-5 \
        [--action-key action] \
        [--force]
"""

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def identify_static_frames(
    actions: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """
    Identify static frames based on action delta.

    A frame i is static if max(abs(action[i+1] - action[i])) < threshold.
    The last frame of each episode is never marked as static.

    Args:
        actions: Action array of shape (N, D) where N is number of frames.
        threshold: Threshold for considering a frame static.

    Returns:
        Boolean array of shape (N,) where True indicates a static frame.
    """
    N = len(actions)
    is_static = np.zeros(N, dtype=bool)

    for i in range(N - 1):
        delta = np.abs(actions[i + 1] - actions[i]).max()
        if delta < threshold:
            is_static[i] = True

    return is_static


def filter_static_frames(
    source_path: str | Path,
    output_path: str | Path,
    repo_id: str,
    threshold: float = 1e-5,
    action_key: str = "action",
    force: bool = False,
) -> LeRobotDataset:
    """
    Filter static frames from a LeRobotDataset.

    Uses LeRobotDataset's native API (create, add_frame, save_episode) to
    properly rebuild the dataset with all metadata automatically computed.

    Args:
        source_path: Path to source dataset.
        output_path: Path for output dataset.
        repo_id: Repository ID for new dataset.
        threshold: Threshold for static frame detection.
        action_key: Key for action in dataset features.
        force: Overwrite existing output if True.

    Returns:
        Newly created LeRobotDataset with static frames removed.
    """
    source_path = Path(source_path)
    output_path = Path(output_path)

    # Handle existing output directory
    if output_path.exists():
        if force:
            logger.info(f"Removing existing output directory: {output_path}")
            shutil.rmtree(output_path)
        else:
            raise FileExistsError(
                f"Output directory already exists: {output_path}. Use --force to overwrite."
            )

    # Load source dataset
    logger.info(f"Loading source dataset from {source_path}")
    src_dataset = LeRobotDataset(repo_id=source_path.name, root=source_path)

    # Create new dataset with same features
    logger.info(f"Creating new dataset at {output_path}")
    dst_dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=src_dataset.fps,
        features=src_dataset.meta.features,
        robot_type=src_dataset.meta.robot_type,
        root=output_path,
        use_videos=len(src_dataset.meta.video_keys) > 0,
    )

    total_frames_original = 0
    total_frames_kept = 0

    # Process each episode
    for ep_idx in tqdm(range(src_dataset.meta.total_episodes), desc="Processing episodes"):
        # Get episode data range from HuggingFace Dataset
        ep_info = src_dataset.meta.episodes[ep_idx]
        ep_start = ep_info["dataset_from_index"]
        ep_end = ep_info["dataset_to_index"]
        ep_length = ep_end - ep_start

        if ep_length == 0:
            continue

        # Load all actions for this episode to identify static frames
        actions = []
        for idx in range(ep_start, ep_end):
            frame = src_dataset[idx]
            actions.append(frame[action_key].numpy() if hasattr(frame[action_key], 'numpy') else np.array(frame[action_key]))
        actions = np.array(actions)

        # Identify static frames
        is_static = identify_static_frames(actions, threshold)

        total_frames_original += ep_length
        frames_kept_in_ep = 0

        # Add non-static frames to new dataset
        for local_idx, global_idx in enumerate(range(ep_start, ep_end)):
            if is_static[local_idx]:
                continue

            # Get frame from source dataset
            frame = src_dataset[global_idx]

            # Build frame dict for add_frame
            frame_dict = {}

            # Get task from source
            task_idx = frame.get("task_index", 0)
            if hasattr(task_idx, 'item'):
                task_idx = task_idx.item()
            # tasks is a pandas DataFrame with task as index
            if src_dataset.meta.tasks is not None and len(src_dataset.meta.tasks) > 0:
                task = src_dataset.meta.tasks.index[task_idx]
            else:
                task = ""
            frame_dict["task"] = task

            # Add all features
            for key in src_dataset.meta.features:
                if key in ["frame_index", "episode_index", "index", "task_index", "timestamp"]:
                    # These are auto-generated by add_frame
                    continue

                if key in frame:
                    value = frame[key]
                    # Convert tensor to numpy if needed
                    if hasattr(value, 'numpy'):
                        value = value.numpy()

                    # Convert image from (C, H, W) to (H, W, C) for add_frame
                    feat_type = src_dataset.meta.features[key].get("dtype", "")
                    if feat_type in ["image", "video"] and value.ndim == 3:
                        value = np.transpose(value, (1, 2, 0))

                    frame_dict[key] = value

            # Add frame to new dataset
            dst_dataset.add_frame(frame_dict)
            frames_kept_in_ep += 1

        # Save episode if we have frames
        if frames_kept_in_ep > 0:
            dst_dataset.save_episode()
            total_frames_kept += frames_kept_in_ep

        frames_removed = ep_length - frames_kept_in_ep
        if frames_removed > 0:
            logger.debug(f"Episode {ep_idx}: removed {frames_removed}/{ep_length} static frames")

    # Finalize dataset - close parquet writers and write footer metadata
    dst_dataset.finalize()

    total_frames_removed = total_frames_original - total_frames_kept
    logger.info(f"Removed {total_frames_removed} static frames ({100*total_frames_removed/total_frames_original:.1f}%)")
    logger.info(f"Original frames: {total_frames_original}")
    logger.info(f"Remaining frames: {total_frames_kept}")

    # Reload dataset to get final state
    final_dataset = LeRobotDataset(repo_id=repo_id, root=output_path)
    logger.info(f"Successfully created filtered dataset with {final_dataset.meta.total_episodes} episodes")
    logger.info(f"Total frames: {final_dataset.meta.total_frames}")

    return final_dataset


def main():
    parser = argparse.ArgumentParser(
        description="Filter static frames from a LeRobotDataset."
    )
    parser.add_argument(
        "--source-path",
        type=str,
        required=True,
        help="Path to the source dataset directory",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        required=True,
        help="Path to save the filtered dataset",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Repository ID for the new dataset",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=1e-5,
        help="Threshold for static frame detection (default: 1e-5)",
    )
    parser.add_argument(
        "--action-key",
        type=str,
        default="action",
        help="Key for action in dataset features (default: action)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output directory if it already exists",
    )

    args = parser.parse_args()

    new_dataset = filter_static_frames(
        source_path=args.source_path,
        output_path=args.output_path,
        repo_id=args.repo_id,
        threshold=args.threshold,
        action_key=args.action_key,
        force=args.force,
    )

    print(f"\nFiltering complete!")
    print(f"New dataset saved to: {args.output_path}")
    print(f"Total episodes: {new_dataset.meta.total_episodes}")
    print(f"Total frames: {new_dataset.meta.total_frames}")


if __name__ == "__main__":
    main()
