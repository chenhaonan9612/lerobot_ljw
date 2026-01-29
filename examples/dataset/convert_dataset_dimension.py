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
Dataset dimension selection converter script.

This script applies DimensionSelectorProcessorStep transformation to a LeRobotDataset,
creating a new dataset with selected dimensions for specified features.

NOTE: This is a simplified wrapper around the generic convert_dataset_with_processors.py script.
For more complex transformations or chaining multiple processors, use convert_dataset_with_processors.py
with a Python config file.

Example:
    python examples/dataset/convert_dataset_dimension.py \\
        --source-path /home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled \\
        --output-path /home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled_DIMENTION_SELECTED \\
        --repo-id tianqirobotic/Pick_Water_V1_Labled_DIMENTION_SELECTED \\
        --targets '{"action": {"start_dim": 7, "end_dim": null}, "observation.state": {"start_dim": 0, "end_dim": 7}}'

Usage:
    The script performs the following transformation:
    - action: selects dimensions from start_dim to end_dim (e.g., [7:] means from dim 7 to the end)
    - observation.state: selects dimensions from start_dim to end_dim (e.g., [0:7] means first 7 dims)

For more advanced usage with multiple processors, see:
    python examples/dataset/convert_dataset_with_processors.py --help
"""

import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.utils import (
    DATA_DIR,
    DEFAULT_DATA_PATH,
    write_info,
    write_stats,
    write_tasks,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_targets(targets_str: str) -> dict:
    """Parse targets JSON string into dict format.

    Args:
        targets_str: JSON string like '{"action": {"start_dim": 7, "end_dim": null}}'

    Returns:
        dict with target configurations
    """
    targets = json.loads(targets_str)
    # Convert "null" strings to None
    for key, value in targets.items():
        if isinstance(value, dict):
            for k, v in value.items():
                if v == "null" or v is None:
                    value[k] = None
    return targets


def compute_new_shape(original_shape: tuple, start_dim: int, end_dim: int | None) -> tuple:
    """Compute the new shape after dimension selection.

    Args:
        original_shape: Original feature shape
        start_dim: Start dimension index
        end_dim: End dimension index (None means to the end)

    Returns:
        New shape tuple
    """
    if len(original_shape) != 1:
        raise ValueError(f"Expected 1D shape, got {original_shape}")

    original_dim = original_shape[0]
    if end_dim is None:
        new_dim = original_dim - start_dim
    else:
        new_dim = end_dim - start_dim

    return (new_dim,)


def slice_array(arr: np.ndarray, start_dim: int, end_dim: int | None) -> np.ndarray:
    """Slice array along the last dimension.

    Args:
        arr: Input array
        start_dim: Start dimension index
        end_dim: End dimension index (None means to the end)

    Returns:
        Sliced array
    """
    if end_dim is None:
        return arr[..., start_dim:]
    return arr[..., start_dim:end_dim]


def convert_dataset_dimension(
    source_path: str | Path,
    output_path: str | Path,
    repo_id: str,
    targets: dict[str, dict[str, int | None]],
    force: bool = False,
) -> LeRobotDataset:
    """Convert a LeRobotDataset by applying dimension selection to specified features.

    This function implements the DimensionSelectorProcessorStep transformation:
    - For each target feature, selects a subset of dimensions based on start_dim and end_dim

    Args:
        source_path: Path to source dataset
        output_path: Path to save the converted dataset
        repo_id: Repository ID for the new dataset
        targets: Dict mapping feature names to dimension selection config
                 Example: {"action": {"start_dim": 7, "end_dim": None},
                          "observation.state": {"start_dim": 0, "end_dim": 7}}
        force: If True, overwrite existing output directory

    Returns:
        The newly created LeRobotDataset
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
                f"Output directory already exists: {output_path}. "
                "Use --force to overwrite."
            )

    logger.info(f"Loading source dataset from {source_path}")
    src_dataset = LeRobotDataset(
        repo_id=source_path.name,
        root=source_path,
    )

    # Validate targets exist in source dataset
    for feature_name in targets:
        if feature_name not in src_dataset.meta.features:
            raise ValueError(f"Feature '{feature_name}' not found in source dataset. "
                           f"Available features: {list(src_dataset.meta.features.keys())}")

    # Compute new features with updated shapes
    new_features = src_dataset.meta.features.copy()
    for feature_name, config in targets.items():
        start_dim = config["start_dim"]
        end_dim = config.get("end_dim")

        original_shape = tuple(src_dataset.meta.features[feature_name]["shape"])
        new_shape = compute_new_shape(original_shape, start_dim, end_dim)

        new_features[feature_name] = src_dataset.meta.features[feature_name].copy()
        new_features[feature_name]["shape"] = list(new_shape)

        # Update names if present
        if new_features[feature_name].get("names") is not None:
            original_names = new_features[feature_name]["names"]
            if isinstance(original_names, list) and len(original_names) > 0:
                if end_dim is None:
                    new_features[feature_name]["names"] = original_names[start_dim:]
                else:
                    new_features[feature_name]["names"] = original_names[start_dim:end_dim]

        logger.info(f"Feature '{feature_name}': shape {original_shape} -> {new_shape}")

    # Create destination metadata
    logger.info(f"Creating new dataset at {output_path}")

    dst_meta = LeRobotDatasetMetadata.create(
        repo_id=repo_id,
        fps=src_dataset.meta.fps,
        features=new_features,
        robot_type=src_dataset.meta.robot_type,
        root=output_path,
        use_videos=len(src_dataset.meta.video_keys) > 0,
        chunks_size=src_dataset.meta.chunks_size,
        data_files_size_in_mb=src_dataset.meta.data_files_size_in_mb,
        video_files_size_in_mb=src_dataset.meta.video_files_size_in_mb,
    )

    # Copy and transform data files
    _copy_and_transform_data(src_dataset, dst_meta, targets)

    # Copy videos (unchanged)
    if src_dataset.meta.video_keys:
        _copy_videos(src_dataset, dst_meta)

    # Copy episodes metadata and recompute stats
    _copy_episodes_metadata_and_recompute_stats(src_dataset, dst_meta, targets)

    # Create and return the new dataset
    new_dataset = LeRobotDataset(
        repo_id=repo_id,
        root=output_path,
    )

    logger.info(f"Successfully created new dataset with {new_dataset.meta.total_episodes} episodes")
    return new_dataset


def _copy_and_transform_data(
    src_dataset: LeRobotDataset,
    dst_meta: LeRobotDatasetMetadata,
    targets: dict[str, dict[str, int | None]],
) -> None:
    """Copy and transform data files with dimension selection."""
    data_dir = src_dataset.root / DATA_DIR
    parquet_files = sorted(data_dir.glob("*/*.parquet"))

    if not parquet_files:
        raise ValueError(f"No parquet files found in {data_dir}")

    for src_path in tqdm(parquet_files, desc="Transforming data files"):
        df = pd.read_parquet(src_path)

        # Apply dimension selection to target features
        for feature_name, config in targets.items():
            if feature_name in df.columns:
                start_dim = config["start_dim"]
                end_dim = config.get("end_dim")

                # Transform each row's feature value
                transformed_values = []
                for val in df[feature_name]:
                    arr = np.array(val)
                    sliced = slice_array(arr, start_dim, end_dim)
                    transformed_values.append(sliced.tolist())
                df[feature_name] = transformed_values

        # Write to destination
        relative_path = src_path.relative_to(src_dataset.root)
        chunk_dir = relative_path.parts[1]
        file_name = relative_path.parts[2]
        chunk_idx = int(chunk_dir.split("-")[1])
        file_idx = int(file_name.split("-")[1].split(".")[0])

        dst_path = dst_meta.root / DEFAULT_DATA_PATH.format(chunk_index=chunk_idx, file_index=file_idx)
        dst_path.parent.mkdir(parents=True, exist_ok=True)

        _write_parquet(df, dst_path, dst_meta)


def _write_parquet(df: pd.DataFrame, path: Path, meta: LeRobotDatasetMetadata) -> None:
    """Write DataFrame to parquet with proper schema."""
    import datasets
    from lerobot.datasets.utils import embed_images, get_hf_features_from_features

    hf_features = get_hf_features_from_features(meta.features)
    ep_dataset = datasets.Dataset.from_dict(df.to_dict(orient="list"), features=hf_features, split="train")

    if len(meta.image_keys) > 0:
        ep_dataset = embed_images(ep_dataset)

    table = ep_dataset.with_format("arrow")[:]
    writer = pq.ParquetWriter(path, schema=table.schema, compression="snappy", use_dictionary=True)
    writer.write_table(table)
    writer.close()


def _copy_videos(src_dataset: LeRobotDataset, dst_meta: LeRobotDatasetMetadata) -> None:
    """Copy video files unchanged."""
    for video_key in src_dataset.meta.video_keys:
        video_files = set()
        for ep_idx in range(len(src_dataset.meta.episodes)):
            try:
                video_files.add(src_dataset.meta.get_video_file_path(ep_idx, video_key))
            except KeyError:
                continue

        for src_path in tqdm(sorted(video_files), desc=f"Copying {video_key} videos"):
            dst_path = dst_meta.root / src_path
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src_dataset.root / src_path, dst_path)


def _copy_episodes_metadata_and_recompute_stats(
    src_dataset: LeRobotDataset,
    dst_meta: LeRobotDatasetMetadata,
    targets: dict[str, dict[str, int | None]],
) -> None:
    """Copy episodes metadata and recompute statistics for transformed features."""
    # Copy tasks
    if src_dataset.meta.tasks is not None:
        write_tasks(src_dataset.meta.tasks, dst_meta.root)
        dst_meta.tasks = src_dataset.meta.tasks.copy()

    # Copy episodes metadata
    episodes_dir = src_dataset.root / "meta/episodes"
    dst_episodes_dir = dst_meta.root / "meta/episodes"
    if episodes_dir.exists():
        shutil.copytree(episodes_dir, dst_episodes_dir, dirs_exist_ok=True)

    # Update info
    dst_meta.info.update({
        "total_episodes": src_dataset.meta.total_episodes,
        "total_frames": src_dataset.meta.total_frames,
        "total_tasks": src_dataset.meta.total_tasks,
        "splits": src_dataset.meta.info.get("splits", {"train": f"0:{src_dataset.meta.total_episodes}"}),
    })

    # Copy video info if present
    if dst_meta.video_keys and src_dataset.meta.video_keys:
        for key in dst_meta.video_keys:
            if key in src_dataset.meta.features:
                dst_meta.info["features"][key]["info"] = src_dataset.meta.info["features"][key].get("info", {})

    write_info(dst_meta.info, dst_meta.root)

    # Recompute stats for transformed features
    logger.info("Recomputing statistics for transformed features...")
    _recompute_stats(src_dataset, dst_meta, targets)


def _recompute_stats(
    src_dataset: LeRobotDataset,
    dst_meta: LeRobotDatasetMetadata,
    targets: dict[str, dict[str, int | None]],
) -> None:
    """Recompute statistics for the new dataset."""
    from lerobot.datasets.compute_stats import RunningQuantileStats

    # Load all data and compute stats
    data_dir = dst_meta.root / DATA_DIR
    parquet_files = sorted(data_dir.glob("*/*.parquet"))

    # Initialize running stats for target features
    running_stats = {}
    for feature_name in targets:
        running_stats[feature_name] = RunningQuantileStats()

    # Process all data
    for pq_path in tqdm(parquet_files, desc="Computing statistics"):
        df = pd.read_parquet(pq_path)
        for feature_name in targets:
            if feature_name in df.columns:
                values = np.array([np.array(v) for v in df[feature_name]])
                running_stats[feature_name].update(values)

    # Build new stats dict
    new_stats = {}
    if src_dataset.meta.stats:
        new_stats = src_dataset.meta.stats.copy()

    # Update stats for transformed features using get_statistics()
    for feature_name, rs in running_stats.items():
        if rs._count >= 2:  # Need at least 2 samples for valid stats
            stats = rs.get_statistics()
            new_stats[feature_name] = {
                "min": stats["min"].tolist() if hasattr(stats["min"], 'tolist') else stats["min"],
                "max": stats["max"].tolist() if hasattr(stats["max"], 'tolist') else stats["max"],
                "mean": stats["mean"].tolist() if hasattr(stats["mean"], 'tolist') else stats["mean"],
                "std": stats["std"].tolist() if hasattr(stats["std"], 'tolist') else stats["std"],
                "q01": stats["q01"].tolist() if hasattr(stats["q01"], 'tolist') else stats["q01"],
                "q99": stats["q99"].tolist() if hasattr(stats["q99"], 'tolist') else stats["q99"],
                "count": int(stats["count"][0]) if hasattr(stats["count"], '__getitem__') else int(stats["count"]),
            }

    # Filter to only include features in the new dataset
    filtered_stats = {k: v for k, v in new_stats.items() if k in dst_meta.features}
    write_stats(filtered_stats, dst_meta.root)


def main():
    parser = argparse.ArgumentParser(
        description="Convert LeRobotDataset by applying dimension selection to features."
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
        help="Path to save the converted dataset",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Repository ID for the new dataset (e.g., 'user/dataset_name')",
    )
    parser.add_argument(
        "--targets",
        type=str,
        default='{"action": {"start_dim": 7, "end_dim": null}, "observation.state": {"start_dim": 0, "end_dim": 7}}',
        help='JSON string specifying dimension selection targets. '
             'Example: \'{"action": {"start_dim": 7, "end_dim": null}, "observation.state": {"start_dim": 0, "end_dim": 7}}\'',
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output directory if it already exists",
    )

    args = parser.parse_args()

    targets = parse_targets(args.targets)

    logger.info("Dimension selection configuration:")
    for feature_name, config in targets.items():
        logger.info(f"  {feature_name}: [{config['start_dim']}:{config.get('end_dim', '')}]")

    new_dataset = convert_dataset_dimension(
        source_path=args.source_path,
        output_path=args.output_path,
        repo_id=args.repo_id,
        targets=targets,
        force=args.force,
    )

    print(f"\nConversion complete!")
    print(f"New dataset saved to: {args.output_path}")
    print(f"Total episodes: {new_dataset.meta.total_episodes}")
    print(f"Total frames: {new_dataset.meta.total_frames}")
    print(f"Features: {list(new_dataset.meta.features.keys())}")
    for feature_name in targets:
        print(f"  {feature_name} shape: {new_dataset.meta.features[feature_name]['shape']}")


if __name__ == "__main__":
    main()
