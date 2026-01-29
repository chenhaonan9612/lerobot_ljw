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
Generic dataset conversion using processor pipelines.

This script applies any ProcessorStep transformation to a LeRobotDataset,
creating a new dataset with transformed features.

Example config file (my_config.py):
    from lerobot.processor import DimensionSelectorProcessorStep, RenameObservationsProcessorStep

    # Required: List of processor step instances
    PROCESSORS = [
        DimensionSelectorProcessorStep(
            targets={
                "action": {"start_dim": 0, "end_dim": 7},
                "observation.state": {"start_dim": 0, "end_dim": 7},
            }
        ),
    ]

    # Optional: Features to remove from the output dataset
    FEATURES_TO_REMOVE = []

    # Optional: Additional feature modifications (for adding new features)
    FEATURE_MODIFICATIONS = {}

Usage:
    python examples/dataset/convert_dataset_with_processors.py \
        --source-path /home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled_Transformed_dimen \
        --output-path /home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled_Transformed_dimen_rel2 \
        --repo-id tianqirobotic/Pick_Water_V1_Labled_Transformed_dimen_rel2 \
        --config /home/lijiawei/VLA_PROJECTS/lerobotpiper/examples/dataset/configs/multi_step_example.py \
        [--force]
"""

import argparse
import importlib.util
import logging
import shutil
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.datasets.compute_stats import RunningQuantileStats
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
from lerobot.processor import DataProcessorPipeline, ProcessorStep
from lerobot.processor.converters import batch_to_transition, transition_to_batch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config Loading
# ---------------------------------------------------------------------------


def load_config(config_path: Path) -> dict[str, Any]:
    """Load Python config file and extract configuration.

    Args:
        config_path: Path to Python config file

    Returns:
        Dict containing processors list and optional configurations

    Raises:
        ValueError: If PROCESSORS is not defined or empty
        TypeError: If PROCESSORS contains non-ProcessorStep instances
    """
    spec = importlib.util.spec_from_file_location("conversion_config", config_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    config = {
        "processors": getattr(module, "PROCESSORS", []),
        "feature_modifications": getattr(module, "FEATURE_MODIFICATIONS", {}),
        "features_to_remove": getattr(module, "FEATURES_TO_REMOVE", []),
        "action_chunk": getattr(module, "ACTION_CHUNK", 1),
    }

    _validate_config(config)
    return config


def _validate_config(config: dict) -> None:
    """Validate config structure.

    Args:
        config: Configuration dictionary

    Raises:
        ValueError: If PROCESSORS list is empty
        TypeError: If any processor is not a ProcessorStep instance
    """
    if not config["processors"]:
        raise ValueError("PROCESSORS list cannot be empty in config file")

    for i, proc in enumerate(config["processors"]):
        if not isinstance(proc, ProcessorStep):
            raise TypeError(
                f"Processor {i} must be a ProcessorStep instance, got {type(proc).__name__}"
            )


# ---------------------------------------------------------------------------
# Feature Schema Transformation
# ---------------------------------------------------------------------------


def compute_output_features(
    source_features: dict[str, dict],
    pipeline: DataProcessorPipeline,
    config: dict,
) -> dict[str, dict]:
    """Compute output feature schema by running transform_features through pipeline.

    Args:
        source_features: Source dataset features dict
        pipeline: DataProcessorPipeline to apply
        config: Configuration dict with optional modifications

    Returns:
        Output feature schema dict
    """
    # Convert to PipelineFeatureType format expected by transform_features
    pipeline_features = _features_to_pipeline_format(source_features)

    # Apply pipeline's transform_features
    transformed = pipeline.transform_features(pipeline_features)

    # Convert back to dataset feature format
    output_features = _pipeline_format_to_features(transformed, source_features)

    # Fix names for DimensionSelectorProcessorStep - need to slice names correctly
    # based on start_dim/end_dim from the processor config
    output_features = _fix_names_for_dimension_selectors(
        output_features, source_features, config["processors"]
    )

    # Apply additional modifications from config
    for key, spec in config.get("feature_modifications", {}).items():
        output_features[key] = spec

    # Remove specified features
    for key in config.get("features_to_remove", []):
        output_features.pop(key, None)

    return output_features


def _fix_names_for_dimension_selectors(
    output_features: dict[str, dict],
    source_features: dict[str, dict],
    processors: list,
) -> dict[str, dict]:
    """Fix feature names for DimensionSelectorProcessorStep.

    The transform_features method only updates shapes, not names.
    This function correctly slices names based on start_dim/end_dim.

    Args:
        output_features: Output features with updated shapes
        source_features: Original source features with names
        processors: List of processor instances

    Returns:
        Output features with correctly sliced names
    """
    from lerobot.processor import DimensionSelectorProcessorStep

    # Collect all dimension selector targets
    for proc in processors:
        if isinstance(proc, DimensionSelectorProcessorStep):
            targets = proc.targets or {}
            default_start = proc.start_dim
            default_end = proc.end_dim

            for target, target_config in targets.items():
                start_dim = target_config.get("start_dim", default_start)
                end_dim = target_config.get("end_dim", default_end)

                # Determine the feature key in output_features
                if target == "action":
                    feat_key = "action"
                elif target.startswith("observation."):
                    feat_key = target
                else:
                    feat_key = target

                # Update names if present
                if feat_key in output_features and feat_key in source_features:
                    src_names = source_features[feat_key].get("names")
                    if src_names and isinstance(src_names, list):
                        if end_dim is None:
                            new_names = src_names[start_dim:]
                        else:
                            new_names = src_names[start_dim:end_dim]
                        output_features[feat_key]["names"] = new_names

    return output_features


def _features_to_pipeline_format(
    features: dict[str, dict]
) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
    """Convert dataset features to PipelineFeatureType format.

    Args:
        features: Dataset feature dict

    Returns:
        Features in pipeline format
    """
    result = {
        PipelineFeatureType.OBSERVATION: {},
        PipelineFeatureType.ACTION: {},
    }

    for key, feat in features.items():
        shape = tuple(feat.get("shape", []))
        dtype = feat.get("dtype", "float32")

        # Determine feature type
        if dtype in ("video", "image"):
            ft = FeatureType.VISUAL
        elif key == "action":
            ft = FeatureType.ACTION
        else:
            ft = FeatureType.STATE

        pf = PolicyFeature(type=ft, shape=shape)

        if key.startswith("observation."):
            result[PipelineFeatureType.OBSERVATION][key] = pf
        elif key == "action":
            result[PipelineFeatureType.ACTION]["action"] = pf

    return result


def _pipeline_format_to_features(
    pipeline_features: dict[PipelineFeatureType, dict[str, PolicyFeature]],
    original_features: dict[str, dict],
) -> dict[str, dict]:
    """Convert pipeline features back to dataset feature format.

    Args:
        pipeline_features: Features from pipeline transform_features
        original_features: Original dataset features for metadata preservation

    Returns:
        Dataset feature dict with updated shapes
    """
    result = {}

    # Copy all original features first
    for key, feat in original_features.items():
        result[key] = feat.copy()

    # Update observation features from pipeline
    for key, pf in pipeline_features.get(PipelineFeatureType.OBSERVATION, {}).items():
        if key in result:
            result[key] = result[key].copy()
            result[key]["shape"] = list(pf.shape)
            # Update names to match new shape if needed
            if result[key].get("names") and len(result[key]["names"]) != pf.shape[-1]:
                # Truncate or extend names
                original_names = result[key]["names"]
                if len(pf.shape) > 0 and len(original_names) > pf.shape[-1]:
                    result[key]["names"] = original_names[:pf.shape[-1]]

    # Update action feature from pipeline
    for key, pf in pipeline_features.get(PipelineFeatureType.ACTION, {}).items():
        feat_key = "action" if key == "action" else key
        if feat_key in result:
            result[feat_key] = result[feat_key].copy()
            result[feat_key]["shape"] = list(pf.shape)
            # Update names to match new shape if needed
            if result[feat_key].get("names") and len(result[feat_key]["names"]) != pf.shape[-1]:
                original_names = result[feat_key]["names"]
                if len(pf.shape) > 0 and len(original_names) > pf.shape[-1]:
                    result[feat_key]["names"] = original_names[:pf.shape[-1]]

    return result


# ---------------------------------------------------------------------------
# Data Transformation
# ---------------------------------------------------------------------------


def apply_pipeline_to_frame(
    frame: dict[str, Any],
    pipeline: DataProcessorPipeline,
    features_to_remove: list[str],
    valid_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Apply processor pipeline to a single frame.

    Args:
        frame: Frame data dict
        pipeline: Pipeline to apply
        features_to_remove: Keys to remove from output
        valid_keys: Set of valid keys to keep in output. If None, keeps keys from original frame.

    Returns:
        Transformed frame dict
    """
    # Determine which keys are valid for output
    if valid_keys is None:
        valid_keys = set(frame.keys())

    # Convert numpy arrays to tensors for processor
    tensor_frame = {}
    for key, value in frame.items():
        if key in features_to_remove:
            continue
        if isinstance(value, np.ndarray):
            tensor_frame[key] = torch.from_numpy(value.copy())
        elif isinstance(value, (list, tuple)) and key not in ["task"]:
            try:
                tensor_frame[key] = torch.tensor(value)
            except (ValueError, TypeError):
                tensor_frame[key] = value
        else:
            tensor_frame[key] = value

    # Apply pipeline using converters
    # Note: We use pipeline._forward() instead of __call__() because we manually handle
    # conversions with batch_to_transition/transition_to_batch to have full control over
    # data type conversions (numpy <-> torch) for dataset storage.
    transition = batch_to_transition(tensor_frame)
    transformed_transition = pipeline._forward(transition)
    result = transition_to_batch(transformed_transition)

    # Convert tensors back to numpy for parquet storage
    # Only keep keys that are in valid_keys and not in features_to_remove
    output = {}
    for key, value in result.items():
        if key in features_to_remove:
            continue
        if key not in valid_keys:
            continue
        if isinstance(value, torch.Tensor):
            output[key] = value.numpy()
        elif value is not None:
            output[key] = value

    # Preserve non-observation/action keys that weren't transformed
    preserve_keys = [
        "timestamp", "frame_index", "episode_index", "index", "task_index", "task"
    ]
    for key in preserve_keys:
        if key in frame and key not in output and key in valid_keys:
            output[key] = frame[key]

    return output


# ---------------------------------------------------------------------------
# Statistics Computation
# ---------------------------------------------------------------------------


def compute_transformed_stats(
    output_path: Path,
    output_features: dict[str, dict],
    source_stats: dict[str, dict] | None = None,
    action_chunk: int = 1,
    source_path: Path | None = None,
    pipeline: "DataProcessorPipeline | None" = None,
) -> dict[str, dict]:
    """Compute statistics for transformed features.

    When action_chunk > 1, computes statistics for action chunks where each
    action in the chunk is relative to the first frame's observation.state.
    This matches PI05 training behavior.

    Args:
        output_path: Path to output dataset
        output_features: Output feature schema
        source_stats: Statistics from source dataset (to copy unchanged features)
        action_chunk: Number of consecutive action frames to use for statistics.
                     When > 1, action stats are computed on action chunks.
        source_path: Path to source dataset (required when action_chunk > 1)
        pipeline: Processor pipeline for computing delta actions (required when action_chunk > 1)

    Returns:
        Statistics dict for all features
    """
    # Identify features that need stats recomputation (numeric, non-index features)
    recompute_features = []
    for key, feat in output_features.items():
        dtype = feat.get("dtype", "float32")
        if dtype not in ("image", "video", "string"):
            if key not in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
                recompute_features.append(key)

    # Initialize running stats for features that need recomputation
    running_stats = {key: RunningQuantileStats() for key in recompute_features}

    # Process all data files
    data_dir = output_path / DATA_DIR
    parquet_files = sorted(data_dir.glob("*/*.parquet"))

    if action_chunk > 1 and "action" in recompute_features:
        # Load source data for action chunk processing
        # We need original absolute actions and states to compute proper delta chunks
        if source_path is None or pipeline is None:
            raise ValueError("source_path and pipeline are required when action_chunk > 1")

        logger.info(f"Computing action statistics with action_chunk={action_chunk}")
        source_data_dir = source_path / DATA_DIR
        source_parquet_files = sorted(source_data_dir.glob("*/*.parquet"))
        source_dfs = [pd.read_parquet(pq_path) for pq_path in source_parquet_files]

        # Also load transformed data for non-action features
        transformed_dfs = [pd.read_parquet(pq_path) for pq_path in parquet_files]

        if source_dfs and transformed_dfs:
            source_data = pd.concat(source_dfs, ignore_index=True)
            transformed_data = pd.concat(transformed_dfs, ignore_index=True)
            _compute_action_chunk_stats(
                source_data, transformed_data, running_stats, recompute_features,
                action_chunk, pipeline
            )
    else:
        # Standard frame-by-frame statistics computation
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

    # Build stats dict - start with recomputed stats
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
        else:
            logger.warning(f"Skipping stats for '{key}': insufficient samples ({rs._count})")

    # Copy stats for features that weren't recomputed (images, videos, index fields)
    # but exist in both source and output features
    if source_stats:
        for key in output_features:
            if key not in new_stats and key in source_stats:
                # Copy source stats for unchanged features
                new_stats[key] = source_stats[key].copy()

    return new_stats


def _compute_action_chunk_stats(
    source_data: pd.DataFrame,
    transformed_data: pd.DataFrame,
    running_stats: dict,
    recompute_features: list[str],
    action_chunk: int,
    pipeline: "DataProcessorPipeline",
) -> None:
    """Compute statistics with action chunk support.

    For action features, fetches action_chunk consecutive frames from source data,
    then computes delta actions relative to the first frame's observation.state
    using the processor pipeline.

    Args:
        source_data: Combined DataFrame with original source data (absolute actions)
        transformed_data: Combined DataFrame with transformed data (for non-action features)
        running_stats: Dict of RunningQuantileStats to update
        recompute_features: List of features to compute stats for
        action_chunk: Number of consecutive action frames
        pipeline: Processor pipeline for computing delta actions
    """
    from lerobot.processor.converters import batch_to_transition, transition_to_batch
    from lerobot.processor.core import TransitionKey
    from lerobot.utils.constants import OBS_STATE

    # Group by episode
    source_episodes = source_data.groupby("episode_index")
    transformed_episodes = transformed_data.groupby("episode_index")

    for ep_idx, src_ep_data in tqdm(source_episodes, desc="Computing action chunk stats"):
        src_ep_data = src_ep_data.sort_values("frame_index").reset_index(drop=True)
        ep_len = len(src_ep_data)

        # Get transformed episode data for non-action features
        if ep_idx in transformed_episodes.groups:
            trans_ep_data = transformed_episodes.get_group(ep_idx)
            trans_ep_data = trans_ep_data.sort_values("frame_index").reset_index(drop=True)

            # Process non-action features from transformed data
            for key in recompute_features:
                if key == "action":
                    continue
                if key in trans_ep_data.columns:
                    try:
                        values = np.array([np.array(v) for v in trans_ep_data[key]])
                        if values.size > 0:
                            running_stats[key].update(values)
                    except (TypeError, ValueError):
                        pass

        # Process action with action_chunk using source data
        if "action" not in src_ep_data.columns or OBS_STATE not in src_ep_data.columns:
            continue

        # For each frame, get action_chunk consecutive actions and compute delta
        # relative to the current frame's observation.state
        for i in range(ep_len):
            try:
                # Get current frame's observation.state
                current_state = np.array(src_ep_data.iloc[i][OBS_STATE])

                # Collect action_chunk consecutive absolute actions
                action_chunk_data = []
                for j in range(action_chunk):
                    if i + j >= ep_len:
                        break
                    action = np.array(src_ep_data.iloc[i + j]["action"])
                    action_chunk_data.append(action)

                if not action_chunk_data:
                    continue

                # Stack actions into (chunk_size, action_dim)
                actions_array = np.stack(action_chunk_data, axis=0)

                # Build transition with chunked actions for processor
                # action shape: (1, chunk_size, action_dim)
                # state shape: (1, action_dim)
                tensor_action = torch.from_numpy(actions_array).unsqueeze(0).float()
                tensor_state = torch.from_numpy(current_state).unsqueeze(0).float()

                # Create transition dict
                frame_dict = {
                    "action": tensor_action,
                    OBS_STATE: tensor_state,
                }

                # Apply pipeline to compute delta actions
                transition = batch_to_transition(frame_dict)
                transformed_transition = pipeline._forward(transition)
                result = transition_to_batch(transformed_transition)

                # Get delta actions and update stats
                delta_actions = result.get("action")
                if delta_actions is not None:
                    if isinstance(delta_actions, torch.Tensor):
                        delta_actions = delta_actions.numpy()
                    # Remove batch dimension: (1, chunk_size, action_dim) -> (chunk_size, action_dim)
                    if delta_actions.ndim == 3:
                        delta_actions = delta_actions.squeeze(0)
                    running_stats["action"].update(delta_actions)

            except (TypeError, ValueError, KeyError) as e:
                logger.debug(f"Skipping frame {i} in episode {ep_idx}: {e}")
                continue


def _to_serializable(value: Any) -> Any:
    """Convert numpy types to JSON-serializable Python types."""
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


# ---------------------------------------------------------------------------
# Main Conversion Logic
# ---------------------------------------------------------------------------


def convert_dataset_with_processors(
    source_path: str | Path,
    output_path: str | Path,
    repo_id: str,
    config: dict,
    force: bool = False,
) -> LeRobotDataset:
    """Convert a LeRobotDataset using a processor pipeline.

    Args:
        source_path: Path to source dataset
        output_path: Path for output dataset
        repo_id: Repository ID for new dataset
        config: Configuration dict with processors and options
        force: Overwrite existing output if True

    Returns:
        Newly created LeRobotDataset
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

    # Build pipeline
    pipeline = DataProcessorPipeline(
        steps=config["processors"],
        name="DatasetConversionPipeline",
        to_transition=batch_to_transition,
        to_output=transition_to_batch,
    )
    logger.info(f"Pipeline with {len(config['processors'])} processors:")
    for i, proc in enumerate(config["processors"]):
        logger.info(f"  [{i}] {type(proc).__name__}")

    # Compute output features
    output_features = compute_output_features(
        src_dataset.meta.features,
        pipeline,
        config,
    )

    # Log feature changes
    logger.info("Feature transformations:")
    for key in set(src_dataset.meta.features.keys()) | set(output_features.keys()):
        src_shape = src_dataset.meta.features.get(key, {}).get("shape")
        dst_shape = output_features.get(key, {}).get("shape")
        if key not in output_features:
            logger.info(f"  {key}: REMOVED")
        elif key not in src_dataset.meta.features:
            logger.info(f"  {key}: ADDED {dst_shape}")
        elif src_shape != dst_shape:
            logger.info(f"  {key}: {src_shape} -> {dst_shape}")

    # Create destination metadata
    logger.info(f"Creating new dataset at {output_path}")
    dst_meta = LeRobotDatasetMetadata.create(
        repo_id=repo_id,
        fps=src_dataset.meta.fps,
        features=output_features,
        robot_type=src_dataset.meta.robot_type,
        root=output_path,
        use_videos=len(src_dataset.meta.video_keys) > 0,
        chunks_size=src_dataset.meta.chunks_size,
        data_files_size_in_mb=src_dataset.meta.data_files_size_in_mb,
        video_files_size_in_mb=src_dataset.meta.video_files_size_in_mb,
    )

    # Transform data files
    _transform_data_files(src_dataset, dst_meta, pipeline, config)

    # Copy videos (unchanged)
    if src_dataset.meta.video_keys:
        _copy_videos(src_dataset, dst_meta, config)

    # Copy episodes metadata and compute stats
    _copy_episodes_metadata(src_dataset, dst_meta, output_path)

    # Compute and write statistics
    logger.info("Computing statistics for transformed features...")
    action_chunk = config.get("action_chunk", 1)
    new_stats = compute_transformed_stats(
        output_path, output_features, src_dataset.meta.stats, action_chunk,
        source_path=source_path, pipeline=pipeline
    )
    write_stats(new_stats, output_path)

    # Create and return the new dataset
    new_dataset = LeRobotDataset(repo_id=repo_id, root=output_path)
    logger.info(f"Successfully created new dataset with {new_dataset.meta.total_episodes} episodes")

    return new_dataset


def _transform_data_files(
    src_dataset: LeRobotDataset,
    dst_meta: LeRobotDatasetMetadata,
    pipeline: DataProcessorPipeline,
    config: dict,
) -> None:
    """Transform and write data files.

    Args:
        src_dataset: Source dataset
        dst_meta: Destination metadata
        pipeline: Pipeline to apply
        config: Configuration with features_to_remove
    """
    data_dir = src_dataset.root / DATA_DIR
    parquet_files = sorted(data_dir.glob("*/*.parquet"))

    if not parquet_files:
        raise ValueError(f"No parquet files found in {data_dir}")

    features_to_remove = config.get("features_to_remove", [])
    valid_keys = set(dst_meta.features.keys())

    for src_path in tqdm(parquet_files, desc="Transforming data files"):
        df = pd.read_parquet(src_path)

        # Transform each row
        transformed_rows = []
        for idx in range(len(df)):
            frame = df.iloc[idx].to_dict()
            transformed = apply_pipeline_to_frame(frame, pipeline, features_to_remove, valid_keys)
            transformed_rows.append(transformed)

        # Build output dataframe
        output_df = pd.DataFrame(transformed_rows)

        # Write to destination
        relative_path = src_path.relative_to(src_dataset.root)
        try:
            # Expected structure: data/chunk-XXX/file-XXX.parquet
            if len(relative_path.parts) < 3:
                raise ValueError(f"Unexpected path structure: {relative_path}")
            chunk_dir = relative_path.parts[1]
            file_name = relative_path.parts[2]
            chunk_idx = int(chunk_dir.split("-")[1])
            file_idx = int(file_name.split("-")[1].split(".")[0])
        except (IndexError, ValueError) as e:
            raise ValueError(
                f"Failed to parse parquet path '{src_path}'. "
                f"Expected format: data/chunk-XXX/file-XXX.parquet"
            ) from e

        dst_path = dst_meta.root / DEFAULT_DATA_PATH.format(
            chunk_index=chunk_idx, file_index=file_idx
        )
        dst_path.parent.mkdir(parents=True, exist_ok=True)

        _write_parquet(output_df, dst_path, dst_meta)


def _write_parquet(df: pd.DataFrame, path: Path, meta: LeRobotDatasetMetadata) -> None:
    """Write DataFrame to parquet with proper schema.

    Args:
        df: DataFrame to write
        path: Output path
        meta: Dataset metadata for schema
    """
    hf_features = get_hf_features_from_features(meta.features)
    ep_dataset = datasets.Dataset.from_dict(
        df.to_dict(orient="list"), features=hf_features, split="train"
    )

    if len(meta.image_keys) > 0:
        ep_dataset = embed_images(ep_dataset)

    table = ep_dataset.with_format("arrow")[:]
    writer = pq.ParquetWriter(
        path, schema=table.schema, compression="snappy", use_dictionary=True
    )
    writer.write_table(table)
    writer.close()


def _copy_videos(
    src_dataset: LeRobotDataset,
    dst_meta: LeRobotDatasetMetadata,
    config: dict,
) -> None:
    """Copy video files unchanged.

    Args:
        src_dataset: Source dataset
        dst_meta: Destination metadata
        config: Configuration with features_to_remove
    """
    features_to_remove = config.get("features_to_remove", [])

    for video_key in src_dataset.meta.video_keys:
        # Skip if video feature was removed
        if video_key in features_to_remove:
            continue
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


def _copy_episodes_metadata(
    src_dataset: LeRobotDataset,
    dst_meta: LeRobotDatasetMetadata,
    output_path: Path,
) -> None:
    """Copy episodes metadata and recompute per-episode statistics.

    Args:
        src_dataset: Source dataset
        dst_meta: Destination metadata
        output_path: Path to output dataset
    """
    from lerobot.datasets.compute_stats import compute_episode_stats

    # Copy tasks
    if src_dataset.meta.tasks is not None:
        write_tasks(src_dataset.meta.tasks, dst_meta.root)
        dst_meta.tasks = src_dataset.meta.tasks.copy()

    # Load all transformed data to compute per-episode statistics
    logger.info("Recomputing per-episode statistics...")
    data_dir = output_path / DATA_DIR
    parquet_files = sorted(data_dir.glob("*/*.parquet"))

    # Load all data
    all_data = []
    for pq_path in parquet_files:
        df = pd.read_parquet(pq_path)
        all_data.append(df)

    if all_data:
        combined_df = pd.concat(all_data, ignore_index=True)
    else:
        combined_df = pd.DataFrame()

    # Read source episodes metadata to get non-stats columns
    src_episodes_dir = src_dataset.root / "meta/episodes"
    src_episode_parquets = sorted(src_episodes_dir.glob("*/*.parquet"))

    if src_episode_parquets:
        src_episodes_df = pd.concat([pd.read_parquet(p) for p in src_episode_parquets], ignore_index=True)
    else:
        src_episodes_df = pd.DataFrame()

    # Recompute episode stats and rebuild episodes metadata
    new_episodes_data = []

    for ep_idx in tqdm(range(src_dataset.meta.total_episodes), desc="Computing episode stats"):
        # Get episode data from transformed dataset
        ep_mask = combined_df["episode_index"] == ep_idx
        ep_df = combined_df[ep_mask]

        if len(ep_df) == 0:
            continue

        # Build episode data dict for compute_episode_stats
        episode_data = {}
        for key in dst_meta.features:
            if key in ep_df.columns:
                values = ep_df[key].tolist()
                if dst_meta.features[key]["dtype"] in ["image", "video"]:
                    # For images/videos, keep as list of paths
                    episode_data[key] = values
                else:
                    # For numerical data, convert to numpy array
                    try:
                        episode_data[key] = np.array([np.array(v) for v in values])
                    except (TypeError, ValueError):
                        continue

        # Compute episode statistics
        ep_stats = compute_episode_stats(episode_data, dst_meta.features)

        # Build episode metadata row
        ep_row = {}

        # Copy non-stats columns and image/video stats from source
        # (images/videos are not transformed, so their stats remain the same)
        if len(src_episodes_df) > ep_idx:
            src_row = src_episodes_df.iloc[ep_idx]
            for col in src_row.index:
                if not col.startswith("stats/"):
                    # Copy non-stats columns (episode_index, length, task, etc.)
                    ep_row[col] = src_row[col]
                else:
                    # Check if this is a stat for an image/video feature
                    # Format: stats/{feature_key}/{stat_name}
                    parts = col.split("/")
                    if len(parts) >= 2:
                        feature_key = "/".join(parts[1:-1])  # Handle keys like observation.images.front
                        if feature_key in dst_meta.features:
                            feat_dtype = dst_meta.features[feature_key].get("dtype")
                            if feat_dtype in ["image", "video"]:
                                ep_row[col] = src_row[col]

        # Add recomputed stats
        for feat_key, feat_stats in ep_stats.items():
            for stat_name, stat_value in feat_stats.items():
                col_name = f"stats/{feat_key}/{stat_name}"
                if isinstance(stat_value, np.ndarray):
                    ep_row[col_name] = stat_value.tolist()
                else:
                    ep_row[col_name] = stat_value

        new_episodes_data.append(ep_row)

    # Write new episodes metadata
    if new_episodes_data:
        new_episodes_df = pd.DataFrame(new_episodes_data)

        # Create episodes directory structure
        dst_episodes_dir = dst_meta.root / "meta/episodes/chunk-000"
        dst_episodes_dir.mkdir(parents=True, exist_ok=True)

        episodes_path = dst_episodes_dir / "file-000.parquet"
        new_episodes_df.to_parquet(episodes_path, index=False)
        logger.info(f"Saved episodes metadata to {episodes_path}")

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
            if key in src_dataset.meta.features and key in dst_meta.info.get("features", {}):
                src_info = src_dataset.meta.info.get("features", {}).get(key, {}).get("info", {})
                if src_info:
                    dst_meta.info["features"][key]["info"] = src_info

    write_info(dst_meta.info, dst_meta.root)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Convert LeRobotDataset using processor pipelines."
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
        "--config",
        type=str,
        required=True,
        help="Path to Python config file defining PROCESSORS list",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite the output directory if it already exists",
    )
    parser.add_argument(
        "--action-chunk",
        type=int,
        default=None,
        help="Action chunk size for statistics computation (overrides config file)",
    )

    args = parser.parse_args()

    # Load config
    logger.info(f"Loading config from {args.config}")
    config = load_config(Path(args.config))

    # Override action_chunk from CLI if provided
    if args.action_chunk is not None:
        config["action_chunk"] = args.action_chunk

    # Convert dataset
    new_dataset = convert_dataset_with_processors(
        source_path=args.source_path,
        output_path=args.output_path,
        repo_id=args.repo_id,
        config=config,
        force=args.force,
    )

    print(f"\nConversion complete!")
    print(f"New dataset saved to: {args.output_path}")
    print(f"Total episodes: {new_dataset.meta.total_episodes}")
    print(f"Total frames: {new_dataset.meta.total_frames}")
    print(f"Features: {list(new_dataset.meta.features.keys())}")
    for key, feat in new_dataset.meta.features.items():
        if "shape" in feat:
            print(f"  {key}: shape={feat['shape']}")


if __name__ == "__main__":
    main()
