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

This is useful for:
- Removing idle/stationary frames from robot demonstrations
- Improving training data quality by focusing on meaningful movements
- Reducing dataset size by removing redundant frames

Usage:
    python -m lerobot.scripts.filter_static_frames \\
        --source-path /path/to/source/dataset \\
        --output-path /path/to/output/dataset \\
        --repo-id user/filtered_dataset \\
        --threshold 1e-5 \\
        [--action-key action] \\
        [--force]

Example:
    python -m lerobot.scripts.filter_static_frames \\
        --source-path /data/robot_demos \\
        --output-path /data/robot_demos_filtered \\
        --repo-id myuser/robot_demos_filtered \\
        --threshold 1e-5
"""

import argparse
import logging
import shutil
from pathlib import Path

import datasets
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from lerobot.datasets.compute_stats import RunningQuantileStats, compute_episode_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.utils import (
    DATA_DIR,
    DEFAULT_DATA_PATH,
    embed_images,
    get_hf_features_from_features,
    write_info,
    write_stats,
    write_tasks,
)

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

    # Create destination metadata (same features as source)
    logger.info(f"Creating new dataset at {output_path}")
    dst_meta = LeRobotDatasetMetadata.create(
        repo_id=repo_id,
        fps=src_dataset.meta.fps,
        features=src_dataset.meta.features,
        robot_type=src_dataset.meta.robot_type,
        root=output_path,
        use_videos=len(src_dataset.meta.video_keys) > 0,
        chunks_size=src_dataset.meta.chunks_size,
        data_files_size_in_mb=src_dataset.meta.data_files_size_in_mb,
        video_files_size_in_mb=src_dataset.meta.video_files_size_in_mb,
    )

    # Process data files and identify static frames
    total_frames_removed = 0
    total_frames_original = 0

    # Load all data to identify static frames per episode
    data_dir = source_path / DATA_DIR
    parquet_files = sorted(data_dir.glob("*/*.parquet"))

    if not parquet_files:
        raise ValueError(f"No parquet files found in {data_dir}")

    # Load all data
    all_dfs = []
    for pq_path in parquet_files:
        df = pd.read_parquet(pq_path)
        all_dfs.append(df)
    combined_df = pd.concat(all_dfs, ignore_index=True)

    total_frames_original = len(combined_df)
    logger.info(f"Total frames in source dataset: {total_frames_original}")

    # Process each episode
    filtered_rows = []
    episode_frame_counts = {}  # Track new frame counts per episode

    for ep_idx in tqdm(range(src_dataset.meta.total_episodes), desc="Filtering episodes"):
        ep_mask = combined_df["episode_index"] == ep_idx
        ep_df = combined_df[ep_mask].copy()

        if len(ep_df) == 0:
            continue

        # Get actions for this episode
        actions = np.array([np.array(a) for a in ep_df[action_key]])

        # Identify static frames
        is_static = identify_static_frames(actions, threshold)

        # Keep non-static frames
        keep_mask = ~is_static
        filtered_ep_df = ep_df[keep_mask].copy()

        # Update frame indices within episode
        filtered_ep_df["frame_index"] = range(len(filtered_ep_df))

        # Update global index (will be recomputed later)
        filtered_rows.append(filtered_ep_df)
        episode_frame_counts[ep_idx] = len(filtered_ep_df)

        frames_removed = is_static.sum()
        if frames_removed > 0:
            logger.debug(f"Episode {ep_idx}: removed {frames_removed}/{len(ep_df)} static frames")

    # Combine filtered data
    if not filtered_rows:
        raise ValueError("No frames remaining after filtering!")

    filtered_df = pd.concat(filtered_rows, ignore_index=True)
    total_frames_removed = total_frames_original - len(filtered_df)

    logger.info(f"Removed {total_frames_removed} static frames ({100*total_frames_removed/total_frames_original:.1f}%)")
    logger.info(f"Remaining frames: {len(filtered_df)}")

    # Recompute global indices
    filtered_df["index"] = range(len(filtered_df))

    # Write filtered data files
    _write_filtered_data(filtered_df, dst_meta)

    # Copy videos (unchanged - video frames still exist, just not referenced)
    if src_dataset.meta.video_keys:
        _copy_videos(src_dataset, dst_meta)

    # Recompute episode metadata with new frame counts
    _write_episode_metadata(
        filtered_df, src_dataset, dst_meta, output_path, episode_frame_counts
    )

    # Compute and write statistics
    logger.info("Computing statistics for filtered dataset...")
    new_stats = _compute_stats(output_path, dst_meta.features)
    write_stats(new_stats, output_path)

    # Create and return the new dataset
    new_dataset = LeRobotDataset(repo_id=repo_id, root=output_path)
    logger.info(f"Successfully created filtered dataset with {new_dataset.meta.total_episodes} episodes")
    logger.info(f"Total frames: {new_dataset.meta.total_frames}")

    return new_dataset


def _write_filtered_data(df: pd.DataFrame, meta: LeRobotDatasetMetadata) -> None:
    """Write filtered data to parquet files."""
    # Group by episode and write
    chunk_size = meta.chunks_size
    data_dir = meta.root / DATA_DIR

    # Simple approach: write all data to chunk-000/file-000.parquet
    # For larger datasets, would need proper chunking
    chunk_dir = data_dir / "chunk-000"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    hf_features = get_hf_features_from_features(meta.features)
    ep_dataset = datasets.Dataset.from_dict(
        df.to_dict(orient="list"), features=hf_features, split="train"
    )

    if len(meta.image_keys) > 0:
        ep_dataset = embed_images(ep_dataset)

    table = ep_dataset.with_format("arrow")[:]
    output_path = chunk_dir / "file-000.parquet"
    writer = pq.ParquetWriter(
        output_path, schema=table.schema, compression="snappy", use_dictionary=True
    )
    writer.write_table(table)
    writer.close()

    logger.info(f"Wrote filtered data to {output_path}")


def _copy_videos(src_dataset: LeRobotDataset, dst_meta: LeRobotDatasetMetadata) -> None:
    """Copy video files unchanged."""
    for video_key in src_dataset.meta.video_keys:
        if video_key not in dst_meta.features:
            continue

        video_files = set()
        for ep_idx in range(len(src_dataset.meta.episodes)):
            try:
                video_files.add(src_dataset.meta.get_video_file_path(ep_idx, video_key))
            except KeyError:
                continue

        for src_video_path in tqdm(sorted(video_files), desc=f"Copying {video_key} videos"):
            dst_video_path = dst_meta.root / src_video_path
            dst_video_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src_dataset.root / src_video_path, dst_video_path)


def _write_episode_metadata(
    filtered_df: pd.DataFrame,
    src_dataset: LeRobotDataset,
    dst_meta: LeRobotDatasetMetadata,
    output_path: Path,
    episode_frame_counts: dict[int, int],
) -> None:
    """Write episode metadata with updated frame counts."""
    # Copy tasks
    if src_dataset.meta.tasks is not None:
        write_tasks(src_dataset.meta.tasks, dst_meta.root)
        dst_meta.tasks = src_dataset.meta.tasks.copy()

    # Build new episodes metadata
    new_episodes_data = []
    current_index = 0

    for ep_idx in range(src_dataset.meta.total_episodes):
        if ep_idx not in episode_frame_counts or episode_frame_counts[ep_idx] == 0:
            continue

        ep_length = episode_frame_counts[ep_idx]
        ep_df = filtered_df[filtered_df["episode_index"] == ep_idx]

        # Build episode data dict for compute_episode_stats
        episode_data = {}
        for key in dst_meta.features:
            if key in ep_df.columns:
                values = ep_df[key].tolist()
                if dst_meta.features[key]["dtype"] in ["image", "video"]:
                    episode_data[key] = values
                else:
                    try:
                        episode_data[key] = np.array([np.array(v) for v in values])
                    except (TypeError, ValueError):
                        continue

        # Compute episode statistics
        ep_stats = compute_episode_stats(episode_data, dst_meta.features)

        # Build episode row
        ep_row = {
            "episode_index": ep_idx,
            "length": ep_length,
            "dataset_from_index": current_index,
            "dataset_to_index": current_index + ep_length,
        }

        # Copy task info from source if available
        src_episodes_df = src_dataset.meta.episodes
        if "task" in src_episodes_df.columns:
            ep_row["task"] = src_episodes_df.iloc[ep_idx]["task"]
        if "task_index" in src_episodes_df.columns:
            ep_row["task_index"] = src_episodes_df.iloc[ep_idx]["task_index"]

        # Add computed stats
        for feat_key, feat_stats in ep_stats.items():
            for stat_name, stat_value in feat_stats.items():
                col_name = f"stats/{feat_key}/{stat_name}"
                if isinstance(stat_value, np.ndarray):
                    ep_row[col_name] = stat_value.tolist()
                else:
                    ep_row[col_name] = stat_value

        new_episodes_data.append(ep_row)
        current_index += ep_length

    # Write episodes metadata
    if new_episodes_data:
        new_episodes_df = pd.DataFrame(new_episodes_data)
        dst_episodes_dir = dst_meta.root / "meta/episodes/chunk-000"
        dst_episodes_dir.mkdir(parents=True, exist_ok=True)
        episodes_path = dst_episodes_dir / "file-000.parquet"
        new_episodes_df.to_parquet(episodes_path, index=False)
        logger.info(f"Saved episodes metadata to {episodes_path}")

    # Update info
    total_frames = sum(episode_frame_counts.values())
    dst_meta.info.update({
        "total_episodes": len(new_episodes_data),
        "total_frames": total_frames,
        "total_tasks": src_dataset.meta.total_tasks,
        "splits": {"train": f"0:{len(new_episodes_data)}"},
    })
    write_info(dst_meta.info, dst_meta.root)


def _compute_stats(output_path: Path, features: dict) -> dict:
    """Compute statistics for the filtered dataset."""
    recompute_features = []
    for key, feat in features.items():
        dtype = feat.get("dtype", "float32")
        if dtype not in ("image", "video", "string"):
            if key not in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
                recompute_features.append(key)

    running_stats = {key: RunningQuantileStats() for key in recompute_features}

    data_dir = output_path / DATA_DIR
    parquet_files = sorted(data_dir.glob("*/*.parquet"))

    for pq_path in tqdm(parquet_files, desc="Computing statistics"):
        df = pd.read_parquet(pq_path)
        for key in recompute_features:
            if key in df.columns:
                try:
                    values = np.array([np.array(v) for v in df[key]])
                    if values.size > 0:
                        running_stats[key].update(values)
                except (TypeError, ValueError):
                    pass

    new_stats = {}
    for key, rs in running_stats.items():
        if rs._count >= 2:
            stats = rs.get_statistics()
            new_stats[key] = {
                "min": _to_serializable(stats["min"]),
                "max": _to_serializable(stats["max"]),
                "mean": _to_serializable(stats["mean"]),
                "std": _to_serializable(stats["std"]),
                "q01": _to_serializable(stats["q01"]),
                "q99": _to_serializable(stats["q99"]),
                "count": int(stats["count"][0]) if hasattr(stats["count"], "__getitem__") else int(stats["count"]),
            }

    return new_stats


def _to_serializable(value):
    """Convert numpy types to JSON-serializable Python types."""
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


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
