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
Convert a LeRobot dataset from codebase version 3.0 back to 2.1 format.

This reverses the v2.1→v3.0 conversion by:
- Splitting concatenated data parquet files back to per-episode files
- Splitting concatenated video files back to per-episode files
- Converting meta/tasks.parquet → meta/tasks.jsonl
- Converting meta/episodes/...parquet → meta/episodes.jsonl
- Reconstructing meta/episodes_stats.jsonl from episodes parquet stats columns
- Updating info.json (codebase_version, paths, etc.)

Usage:

Convert a local v3.0 dataset to v2.1:
```bash
python tools/dataset/convert_dataset_v30_to_v21.py \
    --source-path /path/to/v30/dataset \
    --output-path /path/to/v21/output
```

Overwrite existing output:
```bash
python tools/dataset/convert_dataset_v30_to_v21.py \
    --source-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle_filter_static_v1_dimen_hand_state \
    --output-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle_filter_static_v1_dimen_hand_state_v21 \
    --force
```
"""

import argparse
import json
import logging
import math
import shutil
import subprocess
from pathlib import Path

import jsonlines
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Features, Image
from tqdm import tqdm

from lerobot.datasets.utils import (
    DATA_DIR,
    EPISODES_DIR,
    INFO_PATH,
    LEGACY_EPISODES_PATH,
    LEGACY_EPISODES_STATS_PATH,
    LEGACY_TASKS_PATH,
    flatten_dict,
    load_info,
    unflatten_dict,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

V21 = "v2.1"
V30 = "v3.0"

# V2.1 path patterns
V21_DATA_PATH = "data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet"
V21_VIDEO_PATH = "videos/chunk-{chunk_index:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def convert_to_json_serializable(obj):
    """Recursively convert numpy arrays and other non-JSON-serializable types to JSON-serializable types."""
    if obj is None:
        return None
    elif isinstance(obj, np.ndarray):
        return [convert_to_json_serializable(item) for item in obj.tolist()]
    elif isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, dict):
        return {k: convert_to_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_json_serializable(item) for item in obj]
    elif hasattr(obj, 'tolist'):  # Handle any array-like object with tolist method
        return convert_to_json_serializable(obj.tolist())
    elif hasattr(obj, 'item'):  # Handle numpy scalar types
        return convert_to_json_serializable(obj.item())
    else:
        return obj


def validate_v30_dataset(root: Path) -> dict:
    """Validate that the dataset is in v3.0 format and return its info."""
    info = load_info(root)
    version = info.get("codebase_version", "unknown")
    if version != V30:
        raise ValueError(
            f"Dataset has codebase version '{version}', expected '{V30}'. "
            f"This script is specifically for converting v3.0 datasets to v2.1."
        )
    return info


def load_v30_episodes(root: Path) -> pd.DataFrame:
    """Load all episode metadata from v3.0 parquet files."""
    episodes_dir = root / EPISODES_DIR
    parquet_files = sorted(episodes_dir.glob("*/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No episode metadata parquet files found in {episodes_dir}")
    dfs = [pd.read_parquet(f) for f in parquet_files]
    return pd.concat(dfs, ignore_index=True).sort_values("episode_index").reset_index(drop=True)


def load_v30_tasks(root: Path) -> pd.DataFrame:
    """Load tasks from v3.0 parquet."""
    tasks_path = root / "meta" / "tasks.parquet"
    if not tasks_path.exists():
        raise FileNotFoundError(f"Tasks file not found: {tasks_path}")
    return pd.read_parquet(tasks_path)


def get_image_keys(info: dict) -> list[str]:
    """Get image feature keys from info."""
    return [key for key, ft in info["features"].items() if ft["dtype"] == "image"]


def get_video_keys(info: dict) -> list[str]:
    """Get video feature keys from info."""
    return [key for key, ft in info["features"].items() if ft["dtype"] == "video"]


def convert_data(root: Path, output_root: Path, info: dict, episodes_df: pd.DataFrame) -> None:
    """Split concatenated v3.0 data parquet files into per-episode v2.1 files.

    In v3.0, multiple episodes are stored in a single parquet file.
    In v2.1, each episode has its own parquet file: data/chunk-000/episode_XXXXXX.parquet
    """
    logger.info("Converting data files (v3.0 → v2.1)...")
    data_dir = root / DATA_DIR
    parquet_files = sorted(data_dir.glob("*/*.parquet"))

    if not parquet_files:
        raise ValueError(f"No data parquet files found in {data_dir}")

    image_keys = get_image_keys(info)

    # Read all data
    all_dfs = [pd.read_parquet(f) for f in parquet_files]
    all_data = pd.concat(all_dfs, ignore_index=True)

    # V2.1 uses chunk-000 for all episodes (simple layout: 1 file per episode)
    chunk_size = 1000
    num_episodes = len(episodes_df)

    for ep_idx in tqdm(range(num_episodes), desc="Writing per-episode data"):
        ep_data = all_data[all_data["episode_index"] == ep_idx].reset_index(drop=True)
        if len(ep_data) == 0:
            logger.warning(f"No data found for episode {ep_idx}, skipping")
            continue

        chunk_idx = ep_idx // chunk_size
        ep_path = output_root / V21_DATA_PATH.format(chunk_index=chunk_idx, episode_index=ep_idx)
        ep_path.parent.mkdir(parents=True, exist_ok=True)

        if len(image_keys) > 0:
            schema = pa.Schema.from_pandas(ep_data)
            features = Features.from_arrow_schema(schema)
            for key in image_keys:
                features[key] = Image()
            schema = features.arrow_schema
        else:
            schema = None

        ep_data.to_parquet(ep_path, index=False, schema=schema)


def convert_videos(root: Path, output_root: Path, info: dict, episodes_df: pd.DataFrame) -> None:
    """Split concatenated v3.0 video files into per-episode v2.1 files.

    V3.0: videos/{video_key}/chunk-XXX/file-XXX.mp4 (concatenated)
    V2.1: videos/chunk-XXX/{video_key}/episode_XXXXXX.mp4 (per-episode)
    """
    video_keys = get_video_keys(info)
    if not video_keys:
        logger.info("No video features found, skipping video conversion")
        return

    logger.info(f"Converting videos for cameras: {video_keys}")
    chunk_size = 1000
    num_episodes = len(episodes_df)

    for video_key in video_keys:
        logger.info(f"Processing video key: {video_key}")

        # Check if timestamp columns exist for this video key
        from_ts_col = f"videos/{video_key}/from_timestamp"
        to_ts_col = f"videos/{video_key}/to_timestamp"
        chunk_col = f"videos/{video_key}/chunk_index"
        file_col = f"videos/{video_key}/file_index"

        has_timestamps = (
            from_ts_col in episodes_df.columns
            and to_ts_col in episodes_df.columns
            and chunk_col in episodes_df.columns
            and file_col in episodes_df.columns
        )

        if not has_timestamps:
            # Try simple copy: each episode might already be a separate file
            logger.warning(
                f"No timestamp columns found for {video_key}, "
                "attempting direct file copy"
            )
            _copy_videos_simple(root, output_root, video_key, num_episodes, chunk_size)
            continue

        # Group episodes by source video file
        episodes_by_file = {}
        for _, row in episodes_df.iterrows():
            ep_idx = int(row["episode_index"])
            src_chunk = int(row[chunk_col])
            src_file = int(row[file_col])
            key = (src_chunk, src_file)
            if key not in episodes_by_file:
                episodes_by_file[key] = []
            episodes_by_file[key].append({
                "episode_index": ep_idx,
                "from_timestamp": float(row[from_ts_col]),
                "to_timestamp": float(row[to_ts_col]),
            })

        # For each source video file, extract per-episode segments
        for (src_chunk, src_file), episodes in tqdm(
            episodes_by_file.items(), desc=f"Splitting {video_key} videos"
        ):
            src_video = (
                root / f"videos/{video_key}/chunk-{src_chunk:03d}/file-{src_file:03d}.mp4"
            )
            if not src_video.exists():
                logger.warning(f"Source video not found: {src_video}, skipping")
                continue

            for ep_info in episodes:
                ep_idx = ep_info["episode_index"]
                from_ts = ep_info["from_timestamp"]
                to_ts = ep_info["to_timestamp"]
                dst_chunk = ep_idx // chunk_size

                dst_video = output_root / V21_VIDEO_PATH.format(
                    chunk_index=dst_chunk, video_key=video_key, episode_index=ep_idx
                )
                dst_video.parent.mkdir(parents=True, exist_ok=True)

                duration = to_ts - from_ts
                if duration <= 0:
                    logger.warning(f"Invalid duration for episode {ep_idx}: {from_ts} -> {to_ts}")
                    continue

                # Use ffmpeg to extract the segment
                cmd = [
                    "ffmpeg", "-y",
                    "-ss", str(from_ts),
                    "-i", str(src_video),
                    "-t", str(duration),
                    "-c", "copy",
                    "-avoid_negative_ts", "1",
                    str(dst_video),
                ]
                result = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=120
                )
                if result.returncode != 0:
                    logger.error(
                        f"ffmpeg failed for episode {ep_idx}: {result.stderr[:200]}"
                    )


def _copy_videos_simple(
    root: Path, output_root: Path, video_key: str, num_episodes: int, chunk_size: int
) -> None:
    """Fallback: directly copy video files when no timestamp info is available."""
    video_dir = root / f"videos/{video_key}"
    video_files = sorted(video_dir.glob("*/*.mp4"))

    for ep_idx, src_path in enumerate(video_files):
        if ep_idx >= num_episodes:
            break
        dst_chunk = ep_idx // chunk_size
        dst_path = output_root / V21_VIDEO_PATH.format(
            chunk_index=dst_chunk, video_key=video_key, episode_index=ep_idx
        )
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)


def convert_tasks(root: Path, output_root: Path) -> None:
    """Convert meta/tasks.parquet → meta/tasks.jsonl

    In v3.0, tasks.parquet has task_index as column and task string as index.
    In v2.1, tasks.jsonl has {"task_index": int, "task": str} per line.
    """
    logger.info("Converting tasks to JSONL format...")
    tasks_df = load_v30_tasks(root)

    output_path = output_root / LEGACY_TASKS_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tasks_list = []
    for idx, row in tasks_df.iterrows():
        # In v3.0, the task string is stored as the DataFrame index
        task_string = str(idx)
        task_index = int(row["task_index"])
        tasks_list.append({
            "task_index": task_index,
            "task": task_string,
        })

    # Sort by task_index
    tasks_list.sort(key=lambda x: x["task_index"])

    with jsonlines.open(output_path, "w") as writer:
        writer.write_all(tasks_list)


def convert_episodes_metadata(
    root: Path, output_root: Path, episodes_df: pd.DataFrame
) -> None:
    """Convert meta/episodes/...parquet → meta/episodes.jsonl"""
    logger.info("Converting episodes metadata to JSONL format...")

    output_path = output_root / LEGACY_EPISODES_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)

    episodes_list = []
    for _, row in episodes_df.iterrows():
        ep_entry = {
            "episode_index": int(row["episode_index"]),
            "length": int(row["length"]) if "length" in row else 0,
        }

        # Include tasks if present
        if "tasks" in row:
            tasks_val = row["tasks"]
            if isinstance(tasks_val, (list, np.ndarray)):
                ep_entry["tasks"] = list(tasks_val)
            else:
                ep_entry["tasks"] = [str(tasks_val)]

        episodes_list.append(ep_entry)

    episodes_list.sort(key=lambda x: x["episode_index"])

    with jsonlines.open(output_path, "w") as writer:
        writer.write_all(episodes_list)


def convert_episodes_stats(
    root: Path, output_root: Path, episodes_df: pd.DataFrame
) -> None:
    """Extract per-episode stats from episodes parquet and write to episodes_stats.jsonl"""
    logger.info("Converting episodes stats to JSONL format...")

    output_path = output_root / LEGACY_EPISODES_STATS_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Stats columns in v3.0 episodes parquet start with "stats/"
    stats_cols = [col for col in episodes_df.columns if col.startswith("stats/")]

    if not stats_cols:
        logger.warning("No stats columns found in episodes metadata, skipping stats conversion")
        return

    stats_list = []
    for _, row in episodes_df.iterrows():
        ep_idx = int(row["episode_index"])
        flat_stats = {}
        for col in stats_cols:
            # col format: "stats/feature_name/stat_name" e.g. "stats/action/mean"
            stat_key = col[len("stats/"):]  # Remove "stats/" prefix
            val = row[col]
            # Convert to JSON serializable immediately
            flat_stats[stat_key] = convert_to_json_serializable(val)

        stats = unflatten_dict(flat_stats)
        # Double-check all values are JSON serializable
        stats = convert_to_json_serializable(stats)

        stats_list.append({
            "episode_index": ep_idx,
            "stats": stats,
        })

    stats_list.sort(key=lambda x: x["episode_index"])

    with jsonlines.open(output_path, "w") as writer:
        writer.write_all(stats_list)


def convert_info(root: Path, output_root: Path, info: dict) -> None:
    """Update info.json from v3.0 to v2.1 format."""
    logger.info("Converting info.json to v2.1 format...")

    new_info = info.copy()
    # Deep copy features
    new_info["features"] = {k: dict(v) for k, v in info["features"].items()}

    # Update version
    new_info["codebase_version"] = V21

    # Restore v2.1 path patterns
    new_info["data_path"] = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"

    video_keys = get_video_keys(info)
    if video_keys:
        new_info["video_path"] = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    else:
        new_info["video_path"] = None

    # Restore v2.1 fields
    episodes_dir = root / EPISODES_DIR
    parquet_files = sorted(episodes_dir.glob("*/*.parquet"))
    episodes_dfs = [pd.read_parquet(f) for f in parquet_files]
    episodes_df = pd.concat(episodes_dfs, ignore_index=True) if episodes_dfs else pd.DataFrame()
    num_episodes = len(episodes_df)

    chunk_size = 1000
    total_chunks = math.ceil(num_episodes / chunk_size) if num_episodes > 0 else 1
    new_info["total_chunks"] = total_chunks
    new_info["total_videos"] = num_episodes * len(video_keys)
    new_info["chunks_size"] = chunk_size  # v2.1 requires this field

    # Remove v3.0-specific fields
    new_info.pop("data_files_size_in_mb", None)
    new_info.pop("video_files_size_in_mb", None)

    # Remove per-feature fps (v3.0 addition)
    for key in new_info["features"]:
        if new_info["features"][key]["dtype"] != "video":
            new_info["features"][key].pop("fps", None)

    output_path = output_root / INFO_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert tuples back to lists for JSON serialization
    serializable_info = _make_json_serializable(new_info)
    with open(output_path, "w") as f:
        json.dump(serializable_info, f, indent=2, ensure_ascii=False)


def _make_json_serializable(obj):
    """Recursively convert non-serializable types for JSON output."""
    if isinstance(obj, dict):
        return {k: _make_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_make_json_serializable(item) for item in obj]
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def convert_dataset_v30_to_v21(
    source_path: str | Path,
    output_path: str | Path,
    force: bool = False,
) -> None:
    """Convert a LeRobot dataset from v3.0 to v2.1 format.

    Args:
        source_path: Path to the v3.0 dataset
        output_path: Path to write the v2.1 dataset
        force: If True, overwrite existing output directory
    """
    source_path = Path(source_path)
    output_path = Path(output_path)

    if output_path.exists():
        if force:
            logger.info(f"Removing existing output directory: {output_path}")
            shutil.rmtree(output_path)
        else:
            raise FileExistsError(
                f"Output directory already exists: {output_path}. "
                "Use --force to overwrite."
            )

    # Validate source is v3.0
    info = validate_v30_dataset(source_path)
    logger.info(f"Source dataset: {source_path}")
    logger.info(f"  codebase_version: {info['codebase_version']}")
    logger.info(f"  total_episodes: {info.get('total_episodes', 'unknown')}")
    logger.info(f"  total_frames: {info.get('total_frames', 'unknown')}")

    # Load episodes metadata (needed by multiple conversion steps)
    episodes_df = load_v30_episodes(source_path)
    logger.info(f"Loaded {len(episodes_df)} episodes metadata")

    # Convert each component
    convert_info(source_path, output_path, info)
    convert_tasks(source_path, output_path)
    convert_episodes_metadata(source_path, output_path, episodes_df)
    convert_episodes_stats(source_path, output_path, episodes_df)
    convert_data(source_path, output_path, info, episodes_df)
    convert_videos(source_path, output_path, info, episodes_df)

    logger.info(f"Conversion complete! v2.1 dataset written to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert a LeRobot dataset from v3.0 to v2.1 format."
    )
    parser.add_argument(
        "--source-path",
        type=str,
        required=True,
        help="Path to the source v3.0 dataset directory",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        required=True,
        help="Path to save the converted v2.1 dataset",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output directory if it already exists",
    )

    args = parser.parse_args()
    convert_dataset_v30_to_v21(
        source_path=args.source_path,
        output_path=args.output_path,
        force=args.force,
    )


if __name__ == "__main__":
    main()
