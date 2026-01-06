#!/usr/bin/env python
"""Compute normalization statistics for a dataset using LeRobot native APIs.

This script computes normalization statistics (mean, std, min, max, quantiles) 
for a dataset, following LeRobot's compute_stats patterns.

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
    sample_indices,
)
from lerobot.datasets.factory import make_dataset
from lerobot.policies.factory import make_policy
from lerobot.utils.utils import init_logging


def compute_stats_for_feature(
    data: np.ndarray,
    is_image: bool = False,
) -> dict[str, np.ndarray]:
    """Compute statistics for a single feature using LeRobot's get_feature_stats.
    
    Args:
        data: Feature data array
        is_image: Whether this is image data (affects axis selection)
        
    Returns:
        Dictionary with min, max, mean, std, count, and quantiles
    """
    if is_image:
        # Image data: (batch, channels, height, width)
        # Compute per-channel stats by reducing over batch, height, width
        stats = get_feature_stats(data, axis=(0, 2, 3), keepdims=True)
        # Squeeze to (channels, 1, 1) format
        stats = {
            k: np.squeeze(v, axis=0) if k != "count" else v 
            for k, v in stats.items()
        }
    else:
        # Vector data: (batch, features)
        stats = get_feature_stats(data, axis=0, keepdims=False)
    
    return stats


def format_stats_for_json(stats: dict[str, np.ndarray], is_image: bool = False) -> dict:
    """Format statistics dictionary for JSON serialization.
    
    Args:
        stats: Statistics dictionary from get_feature_stats
        is_image: Whether this is image data
        
    Returns:
        JSON-serializable dictionary
    """
    result = {}
    
    for key, value in stats.items():
        if key == "count":
            # Count is always a single integer in a list
            result[key] = [int(value.item())]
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


class DatasetStatsComputer:
    """Compute statistics for a LeRobot dataset using native APIs."""
    
    def __init__(
        self,
        dataset,
        feature_keys: list[str],
        max_samples: int | None = None,
        batch_size: int = 32,
    ):
        self.dataset = dataset
        self.feature_keys = feature_keys
        self.batch_size = batch_size
        
        # Determine number of samples using LeRobot's estimate_num_samples
        dataset_len = len(dataset)
        if max_samples is None:
            self.num_samples = estimate_num_samples(dataset_len)
        else:
            self.num_samples = min(max_samples, dataset_len)
        
        # Get sample indices using LeRobot's sample_indices pattern
        if self.num_samples < dataset_len:
            self.sample_idx = sample_indices(dataset_len)[:self.num_samples]
        else:
            self.sample_idx = list(range(dataset_len))
        
        logging.info(f"Dataset size: {dataset_len}, sampling {len(self.sample_idx)} frames")
    
    def _is_image_key(self, key: str) -> bool:
        """Check if a feature key corresponds to image data."""
        return "image" in key.lower()
    
    def compute(self) -> dict[str, dict]:
        """Compute statistics for all features.
        
        Returns:
            Dictionary mapping feature keys to their statistics
        """
        # Initialize running stats for each feature
        # Use RunningQuantileStats for incremental computation
        running_stats: dict[str, RunningQuantileStats] = {}
        image_batch_stats: dict[str, list] = {}
        
        for key in self.feature_keys:
            if self._is_image_key(key):
                image_batch_stats[key] = []
            else:
                running_stats[key] = RunningQuantileStats()
        
        # Process samples in batches
        num_batches = (len(self.sample_idx) + self.batch_size - 1) // self.batch_size
        
        for batch_start in tqdm.tqdm(
            range(0, len(self.sample_idx), self.batch_size),
            total=num_batches,
            desc="Computing stats"
        ):
            batch_end = min(batch_start + self.batch_size, len(self.sample_idx))
            batch_indices = self.sample_idx[batch_start:batch_end]
            
            # Collect batch data for each feature
            batch_data = {key: [] for key in self.feature_keys}
            
            for idx in batch_indices:
                sample = self.dataset[idx]
                for key in self.feature_keys:
                    if key in sample:
                        val = sample[key]
                        if isinstance(val, torch.Tensor):
                            val = val.numpy()
                        batch_data[key].append(val)
            
            # Process each feature
            for key in self.feature_keys:
                if not batch_data[key]:
                    continue
                
                data = np.stack(batch_data[key], axis=0)
                
                # Skip non-numeric data
                if not np.issubdtype(data.dtype, np.number):
                    continue
                
                # Convert to float
                data = data.astype(np.float32)
                
                # Check for NaN/Inf
                if np.any(np.isnan(data)) or np.any(np.isinf(data)):
                    logging.warning(f"Found NaN/Inf in {key}, skipping batch")
                    continue
                
                if self._is_image_key(key):
                    # Image processing: downsample and compute batch stats
                    if data.ndim == 4:
                        # Downsample each image
                        downsampled = []
                        for i in range(data.shape[0]):
                            img = auto_downsample_height_width(data[i])
                            downsampled.append(img)
                        data = np.stack(downsampled, axis=0)
                        
                        # Normalize to [0, 1] if needed (assuming uint8 range)
                        if data.max() > 1.0:
                            data = data / 255.0
                        
                        # Compute batch stats using get_feature_stats
                        batch_stats = get_feature_stats(data, axis=(0, 2, 3), keepdims=True)
                        image_batch_stats[key].append(batch_stats)
                else:
                    # Vector data: handle action horizon
                    if key == "action" and data.ndim == 3:
                        # Take first step only: [batch, horizon, dim] -> [batch, dim]
                        data = data[:, 0, :]
                    
                    # Update running stats
                    running_stats[key].update(data)
        
        # Aggregate final statistics
        final_stats = {}
        
        # Process image stats
        for key, batch_list in image_batch_stats.items():
            if not batch_list:
                logging.warning(f"No stats collected for {key}")
                continue
            
            try:
                aggregated = aggregate_feature_stats(batch_list)
                final_stats[key] = format_stats_for_json(aggregated, is_image=True)
                logging.info(f"{key}: count={final_stats[key]['count'][0]}")
            except Exception as e:
                logging.warning(f"Could not aggregate stats for {key}: {e}")
        
        # Process vector stats
        for key, rs in running_stats.items():
            try:
                if rs._count < 2:
                    logging.warning(f"Insufficient data for {key} (count={rs._count})")
                    continue
                
                stats = rs.get_statistics()
                final_stats[key] = format_stats_for_json(stats, is_image=False)
                logging.info(f"{key}: count={final_stats[key]['count'][0]}")
            except Exception as e:
                logging.warning(f"Could not get stats for {key}: {e}")
        
        return final_stats


@parser.wrap()
def main(
    cfg: TrainPipelineConfig,
    max_samples: int | None = None,
    output_dir: Path | None = None,
):
    """Main entry point for computing normalization statistics.
    
    Args:
        cfg: Training pipeline configuration
        max_samples: Maximum number of samples to use (None = auto)
        output_dir: Output directory for stats.json
    """
    init_logging()
    
    logging.info(f"Loading dataset: {cfg.dataset.repo_id}")
    dataset = make_dataset(cfg)
    
    # Get feature keys from policy config
    logging.info("Creating policy to get feature keys...")
    policy = make_policy(
        cfg=cfg.policy,
        ds_meta=dataset.meta,
        rename_map=cfg.rename_map,
    )
    
    feature_keys = []
    if policy.config.input_features:
        feature_keys.extend(list(policy.config.input_features.keys()))
    if policy.config.output_features:
        feature_keys.extend(list(policy.config.output_features.keys()))
    feature_keys = list(set(feature_keys))
    
    logging.info(f"Computing stats for features: {feature_keys}")
    
    # Compute statistics
    computer = DatasetStatsComputer(
        dataset=dataset,
        feature_keys=feature_keys,
        max_samples=max_samples,
        batch_size=cfg.batch_size,
    )
    
    stats = computer.compute()
    
    # Save to JSON
    if output_dir is None:
        output_path = Path("stats.json")
    else:
        output_path = Path(output_dir) / "stats.json"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    logging.info(f"Writing stats to: {output_path}")
    with open(output_path, 'w') as f:
        json.dump(stats, f, indent=4)
    
    logging.info("Done!")


if __name__ == "__main__":
    main()
