#!/usr/bin/env python
"""Compute normalization statistics for LeRobot v3.0 datasets.

This script follows OpenPI's computation logic:
1. Iterate through dataset using DataLoader (batch processing)
2. Use RunningStats for incremental mean/std computation
3. Compute stats on raw data (state, action) without complex transforms

Key differences from v2:
- Simpler data flow: DataLoader -> batch -> RunningStats.update()
- No per-episode aggregation (uses running statistics directly)
- Follows OpenPI's pattern of computing stats on ["state", "actions"] keys

Usage:
    python src/lerobot/scripts/compute_norm_stats_v3.py \
        --repo_id=tianqirobotic/Pick_Water_V1_Labled \
        --root=/path/to/dataset \
        --output_dir=./stats_output

    # With max_frames limit for faster testing:
    python src/lerobot/scripts/compute_norm_stats_v3.py \
        --repo_id=tianqirobotic/Pick_Water_V1_Labled \
        --root=/path/to/dataset \
        --max_frames=10000
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tqdm
import tyro

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.normalize import RunningStats, NormStats


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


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


def create_dataloader(
    dataset: LeRobotDataset,
    batch_size: int,
    num_workers: int,
    max_frames: int | None = None,
) -> tuple[torch.utils.data.DataLoader, int]:
    """Create DataLoader following OpenPI's pattern.

    Args:
        dataset: LeRobot dataset
        batch_size: Batch size
        num_workers: Number of workers
        max_frames: Max frames to sample (None = use all)

    Returns:
        Tuple of (DataLoader, num_batches)
    """
    dataset_len = len(dataset)

    if max_frames is not None and max_frames < dataset_len:
        # Sample random indices like OpenPI does
        indices = torch.randperm(dataset_len)[:max_frames].tolist()
        sampler = torch.utils.data.SubsetRandomSampler(indices)
        num_batches = max_frames // batch_size
        shuffle = False
    else:
        sampler = None
        num_batches = dataset_len // batch_size
        shuffle = False  # No need to shuffle for stats computation

    def collate_fn(batch: list[dict]) -> dict:
        """Collate function that handles mixed types."""
        if not batch:
            return {}

        result = {}
        for key in batch[0].keys():
            values = [item[key] for item in batch]

            # Skip string values
            if isinstance(values[0], str):
                continue

            # Convert to tensor and stack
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
        drop_last=True,  # Drop last incomplete batch for consistent stats
        pin_memory=True,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    return dataloader, num_batches


def format_stats_for_json(stats: NormStats) -> dict:
    """Format NormStats to JSON-serializable dict.

    Follows LeRobot's stats.json format.
    """
    result = {
        "mean": stats.mean.tolist(),
        "std": stats.std.tolist(),
        "min": stats.min.tolist(),
        "max": stats.max.tolist(),
        "count": [int(stats.count)],
    }

    # Add quantiles if available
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
    1. Create DataLoader
    2. Initialize RunningStats for each key
    3. Iterate batches and update stats
    4. Save results
    """
    logging.info(f"Loading dataset: {cfg.repo_id}")

    dataset = LeRobotDataset(
        repo_id=cfg.repo_id,
        root=cfg.root,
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

    # Create DataLoader (OpenPI pattern)
    dataloader, num_batches = create_dataloader(
        dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        max_frames=cfg.max_frames,
    )

    logging.info(f"Processing {num_batches} batches (batch_size={cfg.batch_size})")

    # Initialize RunningStats for each key (OpenPI pattern)
    stats = {key: RunningStats() for key in keys_to_compute}

    # Iterate through batches and update stats (OpenPI pattern)
    for batch in tqdm.tqdm(dataloader, total=num_batches, desc="Computing stats"):
        for key in keys_to_compute:
            if key not in batch:
                continue

            data = batch[key]

            # Convert to numpy
            if isinstance(data, torch.Tensor):
                data = data.cpu().float().numpy()

            # Skip if invalid
            if data is None or data.size == 0:
                continue

            # Check for NaN/Inf
            if np.any(np.isnan(data)) or np.any(np.isinf(data)):
                logging.warning(f"Found NaN/Inf in {key}, skipping batch")
                continue

            # Handle action horizon dimension: (batch, horizon, dim) -> (batch, dim)
            # OpenPI takes first timestep: data[:, 0, :]
            if key == cfg.action_key and data.ndim == 3:
                original_shape = data.shape
                data = data[:, 0, :]  # Take first action in horizon
                if stats[key]._count == 0:
                    logging.info(f"{key}: taking first timestep, {original_shape} -> {data.shape}")

            # Update running stats (OpenPI pattern)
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

    logging.info("Done!")


if __name__ == "__main__":
    tyro.cli(main)
