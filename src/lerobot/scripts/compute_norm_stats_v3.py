#!/usr/bin/env python
"""Compute normalization statistics for LeRobot v3.0 datasets.

This script follows OpenPI's computation logic:
1. Iterate through dataset using DataLoader (batch processing)
2. Load action chunks using delta_timestamps (like OpenPI's action_horizon)
3. Apply user-configured processors (DimensionSelector, AbsoluteToRelative, etc.)
4. Use RunningStats for incremental mean/std computation

Key features:
- Supports action_horizon for loading action chunks (OpenPI pattern)
- Supports processor pipeline for data transformation before stats computation
- Follows OpenPI's pattern: DataLoader -> Processor -> RunningStats.update()
- Configurable dimension selection and relative action conversion

Usage:
    # Basic usage (no processor, no action chunk):
    python src/lerobot/scripts/compute_norm_stats_v3.py \
        --cfg.repo-id tianqirobotic/Pick_Water_V1_Labled \
        --cfg.root /path/to/dataset

    # With action horizon (load 50 future actions per frame, like OpenPI):
    python src/lerobot/scripts/compute_norm_stats_v3.py \
        --cfg.repo-id tianqirobotic/Pick_Water_V1_Labled \
        --cfg.root /path/to/dataset \
        --cfg.action-horizon 50

    # With dimension selection:
    python src/lerobot/scripts/compute_norm_stats_v3.py \
        --cfg.repo-id tianqirobotic/Pick_Water_V1_Labled \
        --cfg.root /path/to/dataset \
        --cfg.action-start-dim 7 \
        --cfg.state-end-dim 7

    # With relative action conversion:
    python src/lerobot/scripts/compute_norm_stats_v3.py \
        --cfg.repo-id tianqirobotic/Pick_Water_V1_Labled \
        --cfg.root /home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled \
        --cfg.use-relative-action

    # Full example with all options:
    python src/lerobot/scripts/compute_norm_stats_v3.py \
        --cfg.repo-id tianqirobotic/Pick_Water_V1_Labled \
        --cfg.root /home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled \
        --cfg.action-horizon 50 \
        --cfg.action-start-dim 7 \
        --cfg.state-end-dim 7 \
        --cfg.use-relative-action \
        --cfg.output-dir /home/lijiawei/VLA_PROJECTS/lerobotpiper/norm_states/pi05/tianqirobotic/Pick_Water_V1_Labled \
        --cfg.max-frames 1000
"""

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tqdm
import tyro

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.processor import (
    DimensionSelectorProcessorStep,
    AbsoluteToRelativeActionProcessorStep,
    ProcessorStep,
)
from lerobot.processor.converters import batch_to_transition, transition_to_batch
from lerobot.processor.core import EnvTransition, TransitionKey
from lerobot.utils.normalize import RunningStats, NormStats


def setup_logging():
    """Setup logging to print to console."""
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)


setup_logging()


@dataclass
class Config:
    """Configuration for stats computation."""

    repo_id: str
    """HuggingFace repo ID or local dataset path."""

    root: Path | None = None
    """Local root directory for the dataset."""

    output_dir: Path | None = None
    """Output directory for stats.json. Defaults to dataset root."""

    batch_size: int = 256
    """Batch size for data loading."""

    num_workers: int = 4
    """Number of workers for data loading."""

    max_frames: int | None = None
    """Maximum number of frames to process. None = use all."""

    action_key: str = "action"
    """Key for action data in dataset."""

    state_key: str = "observation.state"
    """Key for state data in dataset."""

    # Action horizon (chunk size) - OpenPI pattern
    action_horizon: int | None = None
    """Number of future action steps to load per frame (like OpenPI's action_horizon).
    If set, will load action[t:t+action_horizon] for each frame t.
    None = load single action per frame."""

    # Dimension selection options
    action_start_dim: int | None = None
    """Start dimension for action slicing (inclusive). None = no slicing."""

    action_end_dim: int | None = None
    """End dimension for action slicing (exclusive). None = to end."""

    state_start_dim: int | None = None
    """Start dimension for state slicing (inclusive). None = no slicing."""

    state_end_dim: int | None = None
    """End dimension for state slicing (exclusive). None = to end."""

    # Relative action conversion
    use_relative_action: bool = False
    """Convert absolute actions to relative actions (action - state)."""


def create_delta_timestamps(action_horizon: int, fps: float) -> dict[str, list[float]]:
    """Create delta_timestamps for loading action chunks.

    This follows OpenPI's pattern where each sample loads action_horizon
    future actions starting from the current frame.

    Args:
        action_horizon: Number of future action steps to load.
        fps: Dataset frames per second.

    Returns:
        delta_timestamps dict for LeRobotDataset.
    """
    # Generate timestamps for action[t], action[t+1], ..., action[t+action_horizon-1]
    # delta = 0 means current frame, delta = 1/fps means next frame, etc.
    action_deltas = [i / fps for i in range(action_horizon)]

    return {
        "action": action_deltas,
    }


def create_processor_pipeline(cfg: Config) -> list[ProcessorStep]:
    """Create processor pipeline based on configuration."""
    steps: list[ProcessorStep] = []

    has_action_slice = cfg.action_start_dim is not None or cfg.action_end_dim is not None
    has_state_slice = cfg.state_start_dim is not None or cfg.state_end_dim is not None

    if has_action_slice or has_state_slice:
        targets = {}
        if has_action_slice:
            targets["action"] = {
                "start_dim": cfg.action_start_dim or 0,
                "end_dim": cfg.action_end_dim,
            }
        if has_state_slice:
            targets["observation.state"] = {
                "start_dim": cfg.state_start_dim or 0,
                "end_dim": cfg.state_end_dim,
            }

        steps.append(DimensionSelectorProcessorStep(targets=targets))
        logging.info(f"Added DimensionSelectorProcessorStep: {targets}")

    if cfg.use_relative_action:
        steps.append(AbsoluteToRelativeActionProcessorStep(delta_indices=range(6)))
        logging.info("Added AbsoluteToRelativeActionProcessorStep")

    return steps


def apply_processors(
    batch: dict[str, Any],
    processors: list[ProcessorStep],
) -> dict[str, Any]:
    """Apply processor pipeline to a batch."""
    if not processors:
        return batch

    transition = batch_to_transition(batch)

    for step in processors:
        transition = step(transition)

    return transition_to_batch(transition)


def create_dataloader(
    dataset: LeRobotDataset,
    batch_size: int,
    num_workers: int,
    max_frames: int | None = None,
) -> tuple[torch.utils.data.DataLoader, int]:
    """Create DataLoader following OpenPI's pattern."""
    dataset_len = len(dataset)

    if max_frames is not None and max_frames < dataset_len:
        indices = torch.randperm(dataset_len)[:max_frames].tolist()
        sampler = torch.utils.data.SubsetRandomSampler(indices)
        num_batches = max_frames // batch_size
        shuffle = False
    else:
        sampler = None
        num_batches = dataset_len // batch_size
        shuffle = False

    def collate_fn(batch: list[dict]) -> dict:
        """Collate function that handles mixed types."""
        if not batch:
            return {}

        result = {}
        for key in batch[0].keys():
            values = [item[key] for item in batch]

            if isinstance(values[0], str):
                result[key] = values
                continue

            if isinstance(values[0], torch.Tensor):
                result[key] = torch.stack(values)
            elif isinstance(values[0], np.ndarray):
                result[key] = torch.from_numpy(np.stack(values))
            elif isinstance(values[0], (int, float)):
                result[key] = torch.tensor(values)

        return result

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        collate_fn=collate_fn,
        drop_last=True,
        pin_memory=False,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    return dataloader, num_batches


def format_stats_for_json(stats: NormStats) -> dict:
    """Format NormStats to JSON-serializable dict."""
    result = {
        "mean": stats.mean.tolist(),
        "std": stats.std.tolist(),
        "min": stats.min.tolist(),
        "max": stats.max.tolist(),
        "count": [int(stats.count)],
    }

    if stats.q01 is not None:
        result["q01"] = stats.q01.tolist()
    if hasattr(stats, "q10") and stats.q10 is not None:
        result["q10"] = stats.q10.tolist()
    if hasattr(stats, "q50") and stats.q50 is not None:
        result["q50"] = stats.q50.tolist()
    if hasattr(stats, "q90") and stats.q90 is not None:
        result["q90"] = stats.q90.tolist()
    if stats.q99 is not None:
        result["q99"] = stats.q99.tolist()

    return result


def main(cfg: Config):
    """Main entry point for computing normalization statistics.

    Follows OpenPI's computation pattern:
    1. Create DataLoader with delta_timestamps for action chunks
    2. Create processor pipeline (DimensionSelector, AbsoluteToRelative, etc.)
    3. Initialize RunningStats for each key
    4. Iterate batches, apply processors, update stats
    5. Save results
    """
    logging.info(f"Loading dataset: {cfg.repo_id}")

    # First load metadata to get fps
    dataset_meta = LeRobotDataset(
        repo_id=cfg.repo_id,
        root=cfg.root,
    )
    fps = dataset_meta.fps
    logging.info(f"Dataset fps: {fps}")

    # Create delta_timestamps if action_horizon is specified
    delta_timestamps = None
    if cfg.action_horizon is not None and cfg.action_horizon > 1:
        delta_timestamps = create_delta_timestamps(cfg.action_horizon, fps)
        logging.info(f"Action horizon: {cfg.action_horizon} steps")
        logging.info(f"Delta timestamps for action: {delta_timestamps['action'][:5]}... (showing first 5)")

    # Reload dataset with delta_timestamps
    dataset = LeRobotDataset(
        repo_id=cfg.repo_id,
        root=cfg.root,
        delta_timestamps=delta_timestamps,
    )
    dataset_len = len(dataset)

    logging.info(f"Dataset size: {dataset_len} frames")
    logging.info(f"Dataset features: {list(dataset.meta.features.keys())}")

    # Verify keys exist in dataset
    features = dataset.meta.features
    keys_to_compute = []

    if cfg.action_key in features:
        keys_to_compute.append(cfg.action_key)
        logging.info(f"Action key '{cfg.action_key}': shape={features[cfg.action_key].get('shape')}")
    else:
        logging.warning(f"Action key '{cfg.action_key}' not found in dataset features")

    if cfg.state_key in features:
        keys_to_compute.append(cfg.state_key)
        logging.info(f"State key '{cfg.state_key}': shape={features[cfg.state_key].get('shape')}")
    else:
        logging.warning(f"State key '{cfg.state_key}' not found in dataset features")

    if not keys_to_compute:
        logging.error("No valid keys to compute stats for!")
        return

    # Create processor pipeline
    processors = create_processor_pipeline(cfg)
    if processors:
        logging.info(f"Processor pipeline: {[type(p).__name__ for p in processors]}")
    else:
        logging.info("No processors configured (computing stats on raw data)")

    # Create DataLoader
    dataloader, num_batches = create_dataloader(
        dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        max_frames=cfg.max_frames,
    )

    logging.info(f"Processing {num_batches} batches (batch_size={cfg.batch_size})")

    # Initialize RunningStats for each key
    stats = {key: RunningStats() for key in keys_to_compute}

    # Track output dimensions after processing
    output_dims = {}

    # Iterate through batches and update stats
    for batch in tqdm.tqdm(dataloader, total=num_batches, desc="Computing stats"):
        # Apply processor pipeline
        try:
            processed_batch = apply_processors(batch, processors)
        except Exception as e:
            logging.warning(f"Error applying processors: {e}, using raw batch")
            processed_batch = batch

        for key in keys_to_compute:
            if key not in processed_batch:
                continue

            data = processed_batch[key]

            # Convert to numpy
            if isinstance(data, torch.Tensor):
                data = data.cpu().float().numpy()
            elif not isinstance(data, np.ndarray):
                continue

            # Skip if invalid
            if data is None or data.size == 0:
                continue

            # Check for NaN/Inf
            if np.any(np.isnan(data)) or np.any(np.isinf(data)):
                logging.warning(f"Found NaN/Inf in {key}, skipping batch")
                continue

            # Handle multi-dimensional data following OpenPI's pattern:
            # RunningStats.update() uses reshape(-1, dim) to flatten all dimensions except the last
            # This means for action with shape (batch, horizon, dim), ALL horizon steps are used
            # Example: (32, 50, 7) -> reshape(-1, 7) -> (1600, 7)
            if key not in output_dims and data.ndim >= 2:
                original_shape = data.shape
                flattened_samples = int(np.prod(data.shape[:-1]))
                logging.info(
                    f"{key}: shape {original_shape} -> flatten to ({flattened_samples}, {data.shape[-1]}) "
                    f"for stats (OpenPI pattern)"
                )

            # Log output dimension on first batch
            if key not in output_dims:
                output_dims[key] = data.shape[-1]
                logging.info(f"{key}: output dimension = {output_dims[key]}")

            # Update running stats
            stats[key].update(data)

    # Get final statistics
    stats_dict = {}
    for key, rs in stats.items():
        if rs._count < 2:
            logging.warning(f"Insufficient data for {key} (count={rs._count})")
            continue

        try:
            norm_stats = rs.get_statistics()
            stats_dict[key] = format_stats_for_json(norm_stats)
            logging.info(
                f"{key}: count={stats_dict[key]['count'][0]}, "
                f"dim={len(stats_dict[key]['mean'])}, "
                f"mean={np.array(stats_dict[key]['mean'])[:3]}..., "
                f"std={np.array(stats_dict[key]['std'])[:3]}..."
            )
        except Exception as e:
            logging.error(f"Error getting stats for {key}: {e}")

    if not stats_dict:
        logging.error("No stats computed!")
        return

    # Determine output path
    if cfg.output_dir is not None:
        output_path = Path(cfg.output_dir) / "stats.json"
    elif cfg.root is not None:
        output_path = Path(cfg.root) / "stats.json"
    else:
        output_path = Path("stats.json")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    logging.info(f"Writing stats to: {output_path}")
    with open(output_path, "w") as f:
        json.dump(stats_dict, f, indent=4)

    # Also log processor config for reproducibility
    processor_config = {
        "action_horizon": cfg.action_horizon,
        "action_start_dim": cfg.action_start_dim,
        "action_end_dim": cfg.action_end_dim,
        "state_start_dim": cfg.state_start_dim,
        "state_end_dim": cfg.state_end_dim,
        "use_relative_action": cfg.use_relative_action,
    }
    logging.info(f"Processor config: {processor_config}")

    logging.info("Done!")


if __name__ == "__main__":
    tyro.cli(main)
