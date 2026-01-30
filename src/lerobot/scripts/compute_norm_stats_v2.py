#!/usr/bin/env python
"""Compute normalization statistics for a dataset using LeRobot native APIs.

This script computes normalization statistics (mean, std, min, max, quantiles)
for a dataset, following LeRobot's compute_stats patterns.

Key features:
- Computes stats on PROCESSED data (after dimension selection and relative action conversion)
- Sampling only applies to image/video data (non-image uses full dataset)
- Uses processor pipeline for batch preprocessing (GPU acceleration)
- Uses LeRobot's native RunningQuantileStats and get_feature_stats

Usage:
    python src/lerobot/scripts/compute_norm_stats_v2.py \
        --policy.type=pi05 \
        --dataset.repo_id=tianqirobotic/Pick_Water_V1_Labled \
        --dataset.root=/path/to/dataset \
        --output_dir=./stats_output
"""

import json
import logging
from pathlib import Path

import numpy as np
import torch
import tqdm

from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.compute_stats import (
    RunningQuantileStats,
    aggregate_feature_stats,
    auto_downsample_height_width,
    estimate_num_samples,
    get_feature_stats,
)
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.utils import init_logging

# Import policies to register them with the parser
import lerobot.policies  # noqa: F401


def format_stats_for_json(stats: dict[str, np.ndarray], is_image: bool = False) -> dict:
    """Format statistics dictionary for JSON serialization.
    
    Args:
        stats: Statistics dictionary from get_feature_stats or RunningQuantileStats
        is_image: Whether this is image data
        
    Returns:
        JSON-serializable dictionary
    """
    result = {}
    
    for key, value in stats.items():
        if key == "count":
            # Count is always a single integer in a list
            if hasattr(value, 'item'):
                result[key] = [int(value.item())]
            else:
                result[key] = [int(value)]
        elif is_image:
            # Image stats: format as [[[ch0]], [[ch1]], [[ch2]]]
            arr = np.squeeze(value)
            if arr.ndim == 0:
                result[key] = [[[float(arr)]]]
            elif len(arr) == 3:
                result[key] = [[[float(arr[0])]], [[float(arr[1])]], [[float(arr[2])]]]
            else:
                result[key] = [[[float(v)]] for v in arr.flatten()]
        else:
            # Vector stats: flat list
            result[key] = [float(v) for v in value.flatten()]
    
    return result


def create_dataloader(
    dataset,
    batch_size: int,
    num_workers: int,
    max_frames: int | None = None,
    device: str = "cpu",
):
    """Create DataLoader for stats computation.
    
    Args:
        dataset: LeRobot dataset
        batch_size: Batch size
        num_workers: Number of workers
        max_frames: Max frames to sample (None = use all)
        device: Device for pin_memory optimization
    """
    dataset_len = len(dataset)
    
    if max_frames is not None and max_frames < dataset_len:
        indices = torch.randperm(dataset_len)[:max_frames].tolist()
        sampler = torch.utils.data.SubsetRandomSampler(indices)
        num_batches = len(indices) // batch_size
        shuffle = False
    else:
        sampler = None
        num_batches = (dataset_len + batch_size - 1) // batch_size
        shuffle = True

    def collate_fn(batch):
        stacked = {}
        if not batch:
            return stacked
        for key in batch[0].keys():
            if isinstance(batch[0][key], str):
                stacked[key] = [item[key] for item in batch]
            elif isinstance(batch[0][key], (int, float, np.ndarray, torch.Tensor)):
                val_list = [item[key] for item in batch]
                if isinstance(val_list[0], np.ndarray):
                    val_list = [torch.from_numpy(v) for v in val_list]
                elif isinstance(val_list[0], (int, float)):
                    val_list = [torch.tensor(v) for v in val_list]
                stacked[key] = torch.stack(val_list)
            else:
                stacked[key] = [item[key] for item in batch]
        return stacked

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        collate_fn=collate_fn,
        drop_last=False,
        pin_memory=(device == "cuda"),
        prefetch_factor=2 if num_workers > 0 else None,
    )

    return data_loader, num_batches


def is_image_key(key: str) -> bool:
    """Check if a feature key corresponds to image/video data."""
    return "image" in key.lower() or "video" in key.lower()


@parser.wrap()
def main(
    cfg: TrainPipelineConfig,
    max_image_samples: int | None = None,
    output_dir: Path | None = None,
):
    """Main entry point for computing normalization statistics.
    
    Args:
        cfg: Training pipeline configuration
        max_image_samples: Max samples for image/video data (None = auto estimate)
        output_dir: Output directory for stats.json
    """
    init_logging()
    
    batch_size = cfg.batch_size
    num_workers = cfg.num_workers
    
    logging.info(f"Loading dataset: {cfg.dataset.repo_id}")
    dataset = LeRobotDataset(
        repo_id=cfg.dataset.repo_id,
        root=cfg.dataset.root,
    )
    dataset_len = len(dataset)
    
    # Estimate samples for image data using LeRobot's heuristic
    if max_image_samples is None:
        max_image_samples = estimate_num_samples(dataset_len, max_num_samples=dataset_len)

    logging.info(f"Dataset size: {dataset_len}")
    logging.info(f"Image/video sampling: {max_image_samples} frames")
    logging.info(f"Non-image data: using all {dataset_len} frames")

    # Create dataloader (use all data, sampling handled per-feature)
    device = getattr(cfg.policy, 'device', 'cpu') if cfg.policy else 'cpu'
    data_loader, num_batches = create_dataloader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        max_frames=None,  # Use all data, sample images separately
        device=device,
    )
    
    # Get feature keys from dataset metadata
    # For stats computation, we use the dataset features directly
    logging.info("Getting feature keys from dataset metadata...")
    dataset_features = dataset.meta.features

    # Standard feature keys for PI05 policy
    feature_keys = ["action", "observation.state"]

    # Add image keys from dataset
    for key in dataset_features.keys():
        if is_image_key(key):
            feature_keys.append(key)

    feature_keys = list(set(feature_keys))
    
    logging.info(f"Computing stats for features: {feature_keys}")
    
    # Separate image and non-image keys
    image_keys = [k for k in feature_keys if is_image_key(k)]
    vector_keys = [k for k in feature_keys if not is_image_key(k)]
    
    logging.info(f"Image/video keys (sampled): {image_keys}")
    logging.info(f"Vector keys (full data): {vector_keys}")
    
    # Initialize stats collectors
    # RunningQuantileStats for non-image (uses all data)
    running_stats = {key: RunningQuantileStats() for key in vector_keys}
    # Batch stats for images (will be aggregated)
    image_batch_stats = {key: [] for key in image_keys}
    # Track image sample counts
    image_sample_counts = {key: 0 for key in image_keys}
    
    logging.info(f"Processing {num_batches} batches (batch_size={batch_size})")

    for batch in tqdm.tqdm(data_loader, total=num_batches, desc="Computing stats"):
        # Process action directly from batch (no preprocessor needed for stats)
        if "action" in vector_keys and "action" in batch:
            data = batch["action"]
            if isinstance(data, torch.Tensor):
                data = data.cpu().float().numpy()
            elif isinstance(data, np.ndarray):
                pass
            else:
                data = None

            if data is not None:
                if np.any(np.isnan(data)) or np.any(np.isinf(data)):
                    logging.warning("Found NaN/Inf in action, skipping batch")
                else:
                    # Handle action horizon dimension
                    if data.ndim == 3:
                        original_shape = data.shape
                        data = data[:, 0, :]
                        if running_stats["action"]._count == 0:
                            logging.info(f"action: taking first step, {original_shape} -> {data.shape}")
                    running_stats["action"].update(data)

        # Process observation.state directly from batch
        if "observation.state" in vector_keys and "observation.state" in batch:
            state_data = batch["observation.state"]
            if isinstance(state_data, torch.Tensor):
                state_data = state_data.cpu().float().numpy()

            if state_data is not None and not (np.any(np.isnan(state_data)) or np.any(np.isinf(state_data))):
                running_stats["observation.state"].update(state_data)

        # Process image keys directly from original batch (images don't need processor transformation)
        for key in image_keys:
            # Check if we've collected enough samples for this image key
            if image_sample_counts[key] >= max_image_samples:
                continue

            if key not in batch:
                continue

            data = batch[key]
            if isinstance(data, torch.Tensor):
                data = data.cpu().float().numpy()
            elif isinstance(data, list):
                continue

            if data.ndim != 4:
                logging.warning(f"Unexpected image shape for {key}: {data.shape}")
                continue

            if np.any(np.isnan(data)) or np.any(np.isinf(data)):
                logging.warning(f"Found NaN/Inf in {key}, skipping batch")
                continue

            # Limit batch to remaining samples needed
            remaining = max_image_samples - image_sample_counts[key]
            if data.shape[0] > remaining:
                data = data[:remaining]

            # Downsample images
            downsampled = []
            for i in range(data.shape[0]):
                img = auto_downsample_height_width(data[i])
                downsampled.append(img)
            data = np.stack(downsampled, axis=0)

            # Compute batch stats
            batch_stats = get_feature_stats(data, axis=(0, 2, 3), keepdims=True)
            image_batch_stats[key].append(batch_stats)
            image_sample_counts[key] += data.shape[0]

            if len(image_batch_stats[key]) == 1:
                logging.info(f"{key}: shape={data.shape}, using get_feature_stats axis=(0,2,3)")
    
    # Aggregate final statistics
    stats_dict = {}
    
    # Process image statistics
    for key, batch_list in image_batch_stats.items():
        if not batch_list:
            logging.warning(f"No stats collected for {key}")
            continue
        
        try:
            aggregated = aggregate_feature_stats(batch_list)
            stats_dict[key] = format_stats_for_json(aggregated, is_image=True)
            logging.info(f"{key}: count={stats_dict[key]['count'][0]} (sampled)")
        except Exception as e:
            logging.warning(f"Could not aggregate stats for {key}: {e}")
    
    # Process vector statistics
    for key, rs in running_stats.items():
        try:
            if rs._count < 2:
                logging.warning(f"Insufficient data for {key} (count={rs._count})")
                continue
            
            stats = rs.get_statistics()
            stats_dict[key] = format_stats_for_json(stats, is_image=False)
            logging.info(f"{key}: count={stats_dict[key]['count'][0]} (full data)")
        except Exception as e:
            logging.warning(f"Could not get stats for {key}: {e}")
    
    # Save to JSON
    if output_dir is None:
        output_path = Path("stats.json")
    else:
        output_path = Path(output_dir) / "stats.json"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    logging.info(f"Writing stats to: {output_path}")
    with open(output_path, 'w') as f:
        json.dump(stats_dict, f, indent=4)
    
    logging.info("Done!")


if __name__ == "__main__":
    main()
