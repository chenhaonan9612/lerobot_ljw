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
Merge Task Annotations from Labeled Dataset to Unlabeled Dataset

This script copies task annotations from a labeled LeRobot dataset to an
unlabeled dataset. Both datasets must have the same episodes with one-to-one
correspondence.

Files modified in target dataset:
1. data/chunk-*/file-*.parquet - Update task_index column
2. meta/tasks.parquet - Copy from source
3. meta/episodes/chunk-*/file-*.parquet - Update tasks column and stats
4. meta/stats.json - Recalculate task_index statistics

Usage:
    python tools/dataset/merge_task_annotations.py \
        --source-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle__filtered_20260203_2127 \
        --target-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle_filter_static_v1 \
        [--dry-run]
"""

import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_source_task_info(source_path: Path) -> tuple[pd.DataFrame, dict[int, list[str]]]:
    """
    Load task information from source dataset.

    Returns:
        tasks_df: DataFrame with task names as index and task_index as column
        episode_tasks: Dict mapping episode_index to list of task names
    """
    # Load tasks.parquet
    tasks_path = source_path / "meta" / "tasks.parquet"
    tasks_df = pd.read_parquet(tasks_path)
    logger.info(f"Loaded {len(tasks_df)} tasks from source")

    # Load episodes to get task mapping per episode
    episodes_dir = source_path / "meta" / "episodes"
    episode_tasks = {}

    for chunk_dir in sorted(episodes_dir.iterdir()):
        if not chunk_dir.is_dir():
            continue
        for parquet_file in sorted(chunk_dir.glob("*.parquet")):
            ep_df = pd.read_parquet(parquet_file)
            for _, row in ep_df.iterrows():
                ep_idx = row["episode_index"]
                tasks = row["tasks"]
                # Convert numpy array to list of strings
                if isinstance(tasks, np.ndarray):
                    tasks = tasks.tolist()
                episode_tasks[ep_idx] = tasks

    logger.info(f"Loaded task info for {len(episode_tasks)} episodes")
    return tasks_df, episode_tasks


def build_task_index_mapping(tasks_df: pd.DataFrame) -> dict[str, int]:
    """Build mapping from task name to task_index."""
    return {task_name: row["task_index"] for task_name, row in tasks_df.iterrows()}


def update_tasks_parquet(source_path: Path, target_path: Path, dry_run: bool = False):
    """Copy tasks.parquet from source to target."""
    source_tasks = source_path / "meta" / "tasks.parquet"
    target_tasks = target_path / "meta" / "tasks.parquet"

    if dry_run:
        logger.info(f"[DRY-RUN] Would copy {source_tasks} to {target_tasks}")
    else:
        shutil.copy2(source_tasks, target_tasks)
        logger.info(f"Copied tasks.parquet from source to target")


def update_data_parquet(
    target_path: Path,
    episode_tasks: dict[int, list[str]],
    task_name_to_index: dict[str, int],
    dry_run: bool = False,
):
    """Update task_index column in data parquet files."""
    data_dir = target_path / "data"

    for chunk_dir in sorted(data_dir.iterdir()):
        if not chunk_dir.is_dir():
            continue

        for parquet_file in sorted(chunk_dir.glob("*.parquet")):
            logger.info(f"Processing {parquet_file}")

            # Read parquet file
            df = pd.read_parquet(parquet_file)
            original_task_indices = df["task_index"].copy()

            # Update task_index based on episode_index
            for idx, row in df.iterrows():
                ep_idx = row["episode_index"]
                if ep_idx in episode_tasks:
                    # Get the first task for this episode (assuming single task per episode)
                    task_name = episode_tasks[ep_idx][0]
                    if task_name in task_name_to_index:
                        df.at[idx, "task_index"] = task_name_to_index[task_name]

            # Check how many values changed
            changed = (original_task_indices != df["task_index"]).sum()
            logger.info(f"  Updated {changed}/{len(df)} task_index values")

            if dry_run:
                logger.info(f"[DRY-RUN] Would write updated data to {parquet_file}")
            else:
                # Write back to parquet
                df.to_parquet(parquet_file, index=False)
                logger.info(f"  Written updated data to {parquet_file}")


def calculate_task_index_stats(task_indices: np.ndarray) -> dict:
    """Calculate statistics for task_index."""
    return {
        "min": [int(task_indices.min())],
        "max": [int(task_indices.max())],
        "mean": [float(task_indices.mean())],
        "std": [float(task_indices.std())],
        "count": [int(len(task_indices))],
        "q01": [float(np.percentile(task_indices, 1))],
        "q10": [float(np.percentile(task_indices, 10))],
        "q50": [float(np.percentile(task_indices, 50))],
        "q90": [float(np.percentile(task_indices, 90))],
        "q99": [float(np.percentile(task_indices, 99))],
    }


def update_episodes_parquet(
    source_path: Path,
    target_path: Path,
    episode_tasks: dict[int, list[str]],
    task_name_to_index: dict[str, int],
    dry_run: bool = False,
):
    """Update tasks column and stats in episodes parquet files."""
    episodes_dir = target_path / "meta" / "episodes"
    source_episodes_dir = source_path / "meta" / "episodes"

    # First, read data parquet to get task_index per episode for stats calculation
    data_dir = target_path / "data"
    episode_task_indices = {}

    for chunk_dir in sorted(data_dir.iterdir()):
        if not chunk_dir.is_dir():
            continue
        for parquet_file in sorted(chunk_dir.glob("*.parquet")):
            df = pd.read_parquet(parquet_file)
            for ep_idx in df["episode_index"].unique():
                ep_data = df[df["episode_index"] == ep_idx]
                episode_task_indices[ep_idx] = ep_data["task_index"].values

    for chunk_dir in sorted(episodes_dir.iterdir()):
        if not chunk_dir.is_dir():
            continue

        for parquet_file in sorted(chunk_dir.glob("*.parquet")):
            logger.info(f"Processing episodes file: {parquet_file}")

            # Get corresponding source file to use its schema (with string tasks)
            relative_path = parquet_file.relative_to(episodes_dir)
            source_parquet_file = source_episodes_dir / relative_path
            if source_parquet_file.exists():
                source_table = pq.read_table(source_parquet_file)
                target_schema = source_table.schema
                logger.info(f"  Using schema from source: {source_parquet_file}")
            else:
                # Fallback to target schema
                target_table = pq.read_table(parquet_file)
                target_schema = target_table.schema
                logger.warning(f"  Source file not found, using target schema")

            # Read target parquet file
            table = pq.read_table(parquet_file)
            df = table.to_pandas()

            # Update tasks column and stats for each episode
            for idx, row in df.iterrows():
                ep_idx = row["episode_index"]

                # Update tasks column - use list of strings
                if ep_idx in episode_tasks:
                    df.at[idx, "tasks"] = episode_tasks[ep_idx]

                # Update task_index stats
                if ep_idx in episode_task_indices:
                    task_indices = episode_task_indices[ep_idx]
                    stats = calculate_task_index_stats(task_indices)

                    df.at[idx, "stats/task_index/min"] = stats["min"]
                    df.at[idx, "stats/task_index/max"] = stats["max"]
                    df.at[idx, "stats/task_index/mean"] = stats["mean"]
                    df.at[idx, "stats/task_index/std"] = stats["std"]
                    df.at[idx, "stats/task_index/count"] = stats["count"]
                    df.at[idx, "stats/task_index/q01"] = stats["q01"]
                    df.at[idx, "stats/task_index/q10"] = stats["q10"]
                    df.at[idx, "stats/task_index/q50"] = stats["q50"]
                    df.at[idx, "stats/task_index/q90"] = stats["q90"]
                    df.at[idx, "stats/task_index/q99"] = stats["q99"]

            if dry_run:
                logger.info(f"[DRY-RUN] Would write updated episodes to {parquet_file}")
            else:
                # Convert back to pyarrow table with source schema (string tasks)
                new_table = pa.Table.from_pandas(df, schema=target_schema)
                pq.write_table(new_table, parquet_file)
                logger.info(f"  Written updated episodes to {parquet_file}")


def update_stats_json(target_path: Path, dry_run: bool = False):
    """Recalculate and update task_index statistics in stats.json."""
    stats_path = target_path / "meta" / "stats.json"

    # Read all task_index values from data parquet
    data_dir = target_path / "data"
    all_task_indices = []

    for chunk_dir in sorted(data_dir.iterdir()):
        if not chunk_dir.is_dir():
            continue
        for parquet_file in sorted(chunk_dir.glob("*.parquet")):
            df = pd.read_parquet(parquet_file)
            all_task_indices.extend(df["task_index"].values)

    all_task_indices = np.array(all_task_indices)
    stats = calculate_task_index_stats(all_task_indices)

    # Read existing stats.json
    with open(stats_path, "r") as f:
        stats_json = json.load(f)

    # Update task_index stats
    stats_json["task_index"] = stats

    if dry_run:
        logger.info(f"[DRY-RUN] Would update stats.json with: {stats}")
    else:
        with open(stats_path, "w") as f:
            json.dump(stats_json, f, indent=2)
        logger.info(f"Updated stats.json with new task_index statistics")


def merge_task_annotations(
    source_path: str | Path,
    target_path: str | Path,
    dry_run: bool = False,
):
    """
    Merge task annotations from source dataset to target dataset.

    Args:
        source_path: Path to labeled source dataset
        target_path: Path to unlabeled target dataset
        dry_run: If True, only print what would be done without making changes
    """
    source_path = Path(source_path)
    target_path = Path(target_path)

    if not source_path.exists():
        raise FileNotFoundError(f"Source path does not exist: {source_path}")
    if not target_path.exists():
        raise FileNotFoundError(f"Target path does not exist: {target_path}")

    logger.info(f"Source dataset: {source_path}")
    logger.info(f"Target dataset: {target_path}")
    if dry_run:
        logger.info("DRY-RUN mode: No changes will be made")

    # Step 1: Load source task information
    logger.info("Step 1: Loading source task information...")
    tasks_df, episode_tasks = load_source_task_info(source_path)
    task_name_to_index = build_task_index_mapping(tasks_df)
    logger.info(f"Task mapping: {task_name_to_index}")

    # Step 2: Copy tasks.parquet
    logger.info("Step 2: Copying tasks.parquet...")
    update_tasks_parquet(source_path, target_path, dry_run)

    # Step 3: Update data parquet files
    logger.info("Step 3: Updating data parquet files...")
    update_data_parquet(target_path, episode_tasks, task_name_to_index, dry_run)

    # Step 4: Update episodes parquet files
    logger.info("Step 4: Updating episodes parquet files...")
    update_episodes_parquet(source_path, target_path, episode_tasks, task_name_to_index, dry_run)

    # Step 5: Update stats.json
    logger.info("Step 5: Updating stats.json...")
    update_stats_json(target_path, dry_run)

    logger.info("Done!")


def main():
    parser = argparse.ArgumentParser(
        description="Merge task annotations from labeled dataset to unlabeled dataset."
    )
    parser.add_argument(
        "--source-path",
        type=str,
        required=True,
        help="Path to the labeled source dataset",
    )
    parser.add_argument(
        "--target-path",
        type=str,
        required=True,
        help="Path to the unlabeled target dataset",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be done without making changes",
    )

    args = parser.parse_args()

    merge_task_annotations(
        source_path=args.source_path,
        target_path=args.target_path,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
