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
Filter Static Frames with State-Action Transformation

This script transforms action data by:
1. Replacing joint positions with next frame's observation.state joint positions
2. Adding hand_joint dimensions from next frame's observation.state
3. Filtering static frames based on joint position and hand joint changes

Transformation:
    For each frame i (except last frame):
        action[i].joint_pos = observation.state[i+1].joint_pos
        action[i].hand_joint = observation.state[i+1].hand_joint
    For last frame:
        action[last].joint_pos = observation.state[last].joint_pos
        action[last].hand_joint = observation.state[last].hand_joint

Static frame detection uses the .pos dimensions (7 joint positions) and
hand_joint dimensions (7 hand joints) in action, total 14 dimensions.

Data format:
    Source action (15 dims):
        [0-2]   right_arm_ee_pos (x, y, z)
        [3-6]   right_arm_ee_quat (x, y, z, w)
        [7]     right_arm_hand_state
        [8-14]  right_arm_joint1-7.pos  <-- Replaced from next state

    Output action (22 dims):
        [0-2]   right_arm_ee_pos (x, y, z)
        [3-6]   right_arm_ee_quat (x, y, z, w)
        [7]     right_arm_hand_state
        [8-14]  right_arm_joint1-7.pos  <-- Replaced from next state
        [15-21] right_arm_hand_joint_0-6  <-- NEW: Added from next state

    observation.state (22 dims):
        [0-6]   right_arm_joint1-7.pos  <-- Source for joint_pos
        [7-9]   right_arm_ee_pos (x, y, z)
        [10-13] right_arm_ee_quat (x, y, z, w)
        [14-20] right_arm_hand_joint_0-6  <-- Source for hand_joint
        [21]    right_arm_cur_grasp_type

Usage:
    python tools/dataset/filter_static_with_state_action.py \
        --source-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle \
        --output-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle_filter_static \
        --repo-id tianqirobotic/Pick_Water_Miracle_filter_static \
        --threshold 1e-5 \
        [--max-episodes N] \
        [--force]
"""

import argparse
import copy
import logging
import shutil
from pathlib import Path

import numpy as np
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Index mappings based on feature.md
# observation.state joint positions: indices 0-6
STATE_JOINT_POS_INDICES = list(range(0, 7))
# observation.state hand joint positions: indices 14-20
STATE_HAND_JOINT_INDICES = list(range(14, 21))
# action joint positions: indices 8-14
ACTION_JOINT_POS_INDICES = list(range(8, 15))
# action hand joint positions (new): indices 15-21
ACTION_HAND_JOINT_INDICES = list(range(15, 22))
# Combined indices for static frame detection (joint_pos + hand_joint)
ACTION_STATIC_DETECTION_INDICES = ACTION_JOINT_POS_INDICES + ACTION_HAND_JOINT_INDICES

# New action feature names to add
NEW_ACTION_HAND_JOINT_NAMES = [
    "right_arm_hand_joint_0",
    "right_arm_hand_joint_1",
    "right_arm_hand_joint_2",
    "right_arm_hand_joint_3",
    "right_arm_hand_joint_4",
    "right_arm_hand_joint_5",
    "right_arm_hand_joint_6",
]


def transform_actions_with_next_state(
    actions: np.ndarray,
    states: np.ndarray,
) -> np.ndarray:
    """
    Transform actions by replacing joint positions and adding hand joints from next frame's state.

    For frame i:
        action[i].joint_pos = state[i+1].joint_pos
        action[i].hand_joint = state[i+1].hand_joint
    For last frame:
        action[last].joint_pos = state[last].joint_pos
        action[last].hand_joint = state[last].hand_joint

    Args:
        actions: Action array of shape (N, 15).
        states: Observation state array of shape (N, 22).

    Returns:
        Transformed action array of shape (N, 22) with hand_joint dimensions added.
    """
    N = len(actions)
    # Expand action from 15 dims to 22 dims (add 7 hand_joint dims)
    transformed_actions = np.zeros((N, 22), dtype=actions.dtype)
    # Copy original 15 dims
    transformed_actions[:, :15] = actions

    for i in range(N):
        if i < N - 1:
            # Use next frame's state
            source_state = states[i + 1]
        else:
            # Last frame: use current frame's state
            source_state = states[i]

        # Copy joint positions from state to action (indices 8-14)
        for state_idx, action_idx in zip(STATE_JOINT_POS_INDICES, ACTION_JOINT_POS_INDICES):
            transformed_actions[i, action_idx] = source_state[state_idx]

        # Copy hand joint positions from state to action (indices 15-21)
        for state_idx, action_idx in zip(STATE_HAND_JOINT_INDICES, ACTION_HAND_JOINT_INDICES):
            transformed_actions[i, action_idx] = source_state[state_idx]

    return transformed_actions


def identify_static_frames(
    actions: np.ndarray,
    threshold: float,
    pos_indices: list[int] | None = None,
) -> np.ndarray:
    """
    Identify static frames based on action delta.

    A frame i is static if max(abs(action[i+1] - action[i])) < threshold.
    The last frame of each episode is never marked as static.

    Args:
        actions: Action array of shape (N, D) where N is number of frames.
        threshold: Threshold for considering a frame static.
        pos_indices: If provided, only use these indices for comparison.
                    If None, use all dimensions.

    Returns:
        Boolean array of shape (N,) where True indicates a static frame.
    """
    N = len(actions)
    is_static = np.zeros(N, dtype=bool)

    for i in range(N - 1):
        if pos_indices is not None:
            delta = np.abs(actions[i + 1, pos_indices] - actions[i, pos_indices]).max()
        else:
            delta = np.abs(actions[i + 1] - actions[i]).max()

        if delta < threshold:
            is_static[i] = True

    return is_static


def filter_static_with_state_action(
    source_path: str | Path,
    output_path: str | Path,
    repo_id: str,
    threshold: float = 1e-5,
    max_episodes: int | None = None,
    max_episode_length: int | None = None,
    force: bool = False,
) -> LeRobotDataset:
    """
    Transform actions and filter static frames from a LeRobotDataset.

    1. Replace action joint positions with next frame's observation.state joint positions
    2. Add hand_joint dimensions from next frame's observation.state to action
    3. Filter static frames based on joint position changes only

    Args:
        source_path: Path to source dataset.
        output_path: Path for output dataset.
        repo_id: Repository ID for new dataset.
        threshold: Threshold for static frame detection.
        max_episodes: Maximum number of episodes to process. If None, process all.
        max_episode_length: Maximum episode length. Episodes exceeding this are skipped.
        force: Overwrite existing output if True.

    Returns:
        Newly created LeRobotDataset with transformed actions and static frames removed.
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

    # Modify features to expand action dimensions (15 -> 22)
    new_features = copy.deepcopy(src_dataset.meta.features)
    if "action" in new_features:
        # Update action shape from 15 to 22 (must be tuple to match numpy shape)
        new_features["action"]["shape"] = (22,)
        # Update action names to include hand_joint
        original_names = list(new_features["action"].get("names", []))
        new_features["action"]["names"] = original_names + NEW_ACTION_HAND_JOINT_NAMES
        logger.info(f"Expanded action dimensions from 15 to 22 (added hand_joint)")

    # Create new dataset with modified features
    logger.info(f"Creating new dataset at {output_path}")
    dst_dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=src_dataset.fps,
        features=new_features,
        robot_type=src_dataset.meta.robot_type,
        root=output_path,
        use_videos=len(src_dataset.meta.video_keys) > 0,
    )

    total_frames_original = 0
    total_frames_kept = 0

    # Determine number of episodes to process
    total_episodes = src_dataset.meta.total_episodes
    if max_episodes is not None:
        total_episodes = min(total_episodes, max_episodes)
        logger.info(f"Processing {total_episodes} episodes (max_episodes={max_episodes})")

    # Process each episode
    for ep_idx in tqdm(range(total_episodes), desc="Processing episodes"):
        # Get episode data range from HuggingFace Dataset
        ep_info = src_dataset.meta.episodes[ep_idx]
        ep_start = ep_info["dataset_from_index"]
        ep_end = ep_info["dataset_to_index"]
        ep_length = ep_end - ep_start

        if ep_length == 0:
            continue

        # Skip episodes that exceed max_episode_length
        if max_episode_length is not None and ep_length > max_episode_length:
            logger.info(f"Skipping episode {ep_idx}: length {ep_length} exceeds max {max_episode_length}")
            continue

        # Load all actions and states for this episode
        actions = []
        states = []
        frames_data = []

        for idx in range(ep_start, ep_end):
            frame = src_dataset[idx]
            frames_data.append(frame)

            action = frame["action"]
            if hasattr(action, 'numpy'):
                action = action.numpy()
            actions.append(np.array(action))

            state = frame["observation.state"]
            if hasattr(state, 'numpy'):
                state = state.numpy()
            states.append(np.array(state))

        actions = np.array(actions)
        states = np.array(states)

        # Transform actions: replace joint positions with next frame's state
        transformed_actions = transform_actions_with_next_state(actions, states)

        # Identify static frames using joint position and hand joint dimensions
        is_static = identify_static_frames(
            transformed_actions,
            threshold,
            pos_indices=ACTION_STATIC_DETECTION_INDICES,
        )

        total_frames_original += ep_length
        frames_kept_in_ep = 0

        # Add non-static frames to new dataset
        for local_idx in range(ep_length):
            if is_static[local_idx]:
                continue

            frame = frames_data[local_idx]

            # Build frame dict for add_frame
            frame_dict = {}

            # Get task from source
            task_idx = frame.get("task_index", 0)
            if hasattr(task_idx, 'item'):
                task_idx = task_idx.item()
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

                if key == "action":
                    # Use transformed action
                    frame_dict["action"] = transformed_actions[local_idx]
                elif key in frame:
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
    if total_frames_original > 0:
        logger.info(f"Removed {total_frames_removed} static frames ({100*total_frames_removed/total_frames_original:.1f}%)")
    else:
        logger.info(f"No frames processed")
    logger.info(f"Original frames: {total_frames_original}")
    logger.info(f"Remaining frames: {total_frames_kept}")

    # Reload dataset to get final state
    final_dataset = LeRobotDataset(repo_id=repo_id, root=output_path)
    logger.info(f"Successfully created filtered dataset with {final_dataset.meta.total_episodes} episodes")
    logger.info(f"Total frames: {final_dataset.meta.total_frames}")

    return final_dataset


def main():
    parser = argparse.ArgumentParser(
        description="Transform actions with next state and filter static frames from a LeRobotDataset."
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
        "--max-episodes",
        type=int,
        default=None,
        help="Maximum number of episodes to process (default: all)",
    )
    parser.add_argument(
        "--max-episode-length",
        type=int,
        default=5000,
        help="Maximum episode length. Episodes exceeding this are skipped (default: 5000)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output directory if it already exists",
    )

    args = parser.parse_args()

    new_dataset = filter_static_with_state_action(
        source_path=args.source_path,
        output_path=args.output_path,
        repo_id=args.repo_id,
        threshold=args.threshold,
        max_episodes=args.max_episodes,
        max_episode_length=args.max_episode_length,
        force=args.force,
    )

    print(f"\nProcessing complete!")
    print(f"New dataset saved to: {args.output_path}")
    print(f"Total episodes: {new_dataset.meta.total_episodes}")
    print(f"Total frames: {new_dataset.meta.total_frames}")


if __name__ == "__main__":
    main()
