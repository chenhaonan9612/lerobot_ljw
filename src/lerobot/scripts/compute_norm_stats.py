"""Compute normalization statistics for a config.

This script is used to compute the normalization statistics for a given config. It
will compute the mean and standard deviation of the data in the dataset and save it
to the config assets directory.
"""

import logging
from pathlib import Path

import numpy as np
import torch
import tqdm
import tyro
from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.policies.factory import make_policy,make_pre_post_processors
from lerobot.processor import EnvTransition, ProcessorStep
from lerobot.processor.device_processor import DeviceProcessorStep
from lerobot.utils import normalize
from lerobot.utils.utils import init_logging
from lerobot.datasets.compute_stats import (
    get_feature_stats, 
    aggregate_feature_stats, 
    estimate_num_samples,
    auto_downsample_height_width,
)



class RemoveStringsProcessorStep(ProcessorStep):
    def __call__(self, transition: EnvTransition) -> EnvTransition:
        # Remove string items from transition
        # We handle top-level keys and observation/info dicts
        for key in list(transition.keys()):
            val = transition[key]
            if self._is_string(val):
                del transition[key]
            elif isinstance(val, dict):
                # Handle nested dicts like observation
                for subkey in list(val.keys()):
                    if self._is_string(val[subkey]):
                        del val[subkey]
        return transition

    def _is_string(self, val) -> bool:
        if isinstance(val, str):
            return True
        if isinstance(val, (list, tuple, np.ndarray)) and len(val) > 0:
            # Check first element
            first = val[0]
            if isinstance(first, str):
                return True
            if isinstance(first, np.str_):
                return True
            if isinstance(val, np.ndarray) and np.issubdtype(val.dtype, np.str_):
                return True
        return False

    def transform_features(self, features):
        return features


def create_torch_dataloader(
    cfg: TrainPipelineConfig,
    batch_size: int,
    num_workers: int,
    max_frames: int | None = None,
):
    """Create DataLoader and preprocessor for computing stats.
    
    Returns:
        tuple: (data_loader, num_batches, preprocessor)
    """
    dataset = make_dataset(cfg)

    # Create preprocessor without dataset stats, as we are computing them.
    # We use the factory to get the correct processor structure for the policy.
    # We pass dataset_stats=None to avoid applying normalization with potentially wrong/missing stats.
    # The normalizer step should ideally act as identity or be skipped if stats are None.
    # This allows us to process data (e.g. image decoding, resizing, key mapping) before computing stats.
    preprocessor, _ = make_pre_post_processors(
        cfg.policy,
        dataset_stats=None,
    )
    
    # For computing statistics, we only need:
    # 1. Image decoding/resizing (implicit in dataset)
    # 2. Renaming (to match policy feature names)
    # 3. Device transfer (for GPU acceleration if available)
    # We DON'T need:
    # - Tokenization (very slow, only needed for model inference)
    # - State preparation/discretization (only needed for model inference)
    # - Batch dimension addition (we already have batches)
    # - Normalization (we're computing the stats for normalization!)
    
    from lerobot.processor import (
        AddBatchDimensionProcessorStep,
        TokenizerProcessorStep,
        NormalizerProcessorStep,
        UnnormalizerProcessorStep,
    )
    from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
    
    # Remove these slow/unnecessary steps:
    steps_to_remove = (
        TokenizerProcessorStep,           # VERY slow, not needed for stats
        Pi05PrepareStateTokenizerProcessorStep,  # Not needed for stats
        AddBatchDimensionProcessorStep,   # DataLoader already creates batches
        NormalizerProcessorStep,          # We're computing normalization stats!
        UnnormalizerProcessorStep,        # Not needed
    )
    
    preprocessor.steps = [
        step for step in preprocessor.steps 
        if not isinstance(step, steps_to_remove)
    ]
    
    logging.info(f"Processor pipeline (optimized for stats computation):")
    for i, step in enumerate(preprocessor.steps):
        logging.info(f"  {i+1}. {step.__class__.__name__}")
    
    # Add RemoveStringsProcessorStep to the pipeline
    # This ensures we don't try to compute stats on string fields
    preprocessor.steps.append(RemoveStringsProcessorStep())

    if max_frames is not None and max_frames < len(dataset):
        # Create a sampler for subset
        indices = torch.randperm(len(dataset))[:max_frames].tolist()
        sampler = torch.utils.data.SubsetRandomSampler(indices)
        num_batches = len(indices) // batch_size
        shuffle = False
    else:
        sampler = None
        num_batches = (len(dataset) + batch_size - 1) // batch_size
        shuffle = True

    # Simple collate function that just stacks tensors (no preprocessing here)
    def collate_fn(batch):
        stacked_batch = {}
        if not batch:
            return stacked_batch
            
        for key in batch[0].keys():
            if isinstance(batch[0][key], str):
                stacked_batch[key] = [item[key] for item in batch]
            elif isinstance(batch[0][key], (int, float, np.ndarray, torch.Tensor)):
                val_list = [item[key] for item in batch]
                if isinstance(val_list[0], np.ndarray):
                    val_list = [torch.from_numpy(v) for v in val_list]
                elif isinstance(val_list[0], (int, float)):
                    val_list = [torch.tensor(v) for v in val_list]
                stacked_batch[key] = torch.stack(val_list)
            else:
                stacked_batch[key] = [item[key] for item in batch]
        
        return stacked_batch

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        collate_fn=collate_fn,
        drop_last=False,
        pin_memory=cfg.policy.device == "cuda",  # Enable pin_memory for faster GPU transfer
        prefetch_factor=2 if num_workers > 0 else None,
    )

    return data_loader, num_batches, preprocessor

@parser.wrap()
def main(
    cfg: TrainPipelineConfig,
    max_frames: int | None = None,
    output_dir: Path | None = None,
):
    init_logging()
    
    # Use config values if not overridden
    batch_size = cfg.batch_size
    num_workers = cfg.num_workers

    logging.info(f"Creating dataloader for dataset: {cfg.dataset.repo_id}")
    
    # First create dataset to get its length for dynamic sampling
    dataset = make_dataset(cfg)
    dataset_len = len(dataset)
    
    # Use LeRobot's estimate_num_samples for dynamic sampling
    # This mimics the original sampling strategy:
    # - 100 samples minimum
    # - ~dataset_len^0.75 samples (sublinear scaling)
    # - 10000 samples maximum
    if max_frames is None:
        max_frames = estimate_num_samples(dataset_len)
    
    logging.info(f"Dataset size: {dataset_len}, sampling {max_frames} frames (using estimate_num_samples)")
    
    data_loader, num_batches, preprocessor = create_torch_dataloader(
        cfg,
        batch_size=batch_size,
        num_workers=num_workers,
        max_frames=1000,
    )

    # Determine keys to compute stats for from the policy features
    # We want to compute stats for keys that are expected by the policy inputs/outputs
    # after preprocessing (e.g. 'observation.state', 'action', etc.)
    # Note: The preprocessor might rename keys (e.g. 'observation.images.laptop' -> 'observation.images.laptop')
    # We collect all feature keys from policy config.
    keys = []
    policy = make_policy(
        cfg=cfg.policy,
        ds_meta=data_loader.dataset.meta,
        rename_map=cfg.rename_map,
    )
    if policy.config.input_features:
        keys.extend(list(policy.config.input_features.keys()))
    if policy.config.output_features:
        keys.extend(list(policy.config.output_features.keys()))
    keys = list(set(keys))

    logging.info(f"Computing stats for keys: {keys}")
    logging.info(f"Processing {num_batches} batches with batch_size={batch_size}, num_workers={num_workers}")
    if max_frames:
        logging.info(f"Using subset of {max_frames} frames")
    
    # Use RunningStats for non-image data, collect batch stats for images
    running_stats = {key: normalize.RunningStats() for key in keys if "images" not in key}
    image_batch_stats = {key: [] for key in keys if "images" in key}

    # Apply preprocessing in the main process (like lerobot_train.py)
    # This enables GPU acceleration for image processing
    for batch in tqdm.tqdm(data_loader, total=num_batches, desc="Computing stats"):
        # Apply preprocessor (including GPU-accelerated operations)
        batch = preprocessor(batch)
        
        for key in keys:
            if key in batch:
                data = batch[key]
                # Convert to numpy array
                if isinstance(data, torch.Tensor):
                    data = data.cpu().float().numpy()
                elif isinstance(data, list):
                    # Skip lists (e.g. text tasks)
                    continue
                
                # Check for NaNs or Infs
                if np.any(np.isnan(data)) or np.any(np.isinf(data)):
                    logging.warning(f"Found NaN/Inf in {key}, skipping batch stats update for this key.")
                    continue

                # For images, use LeRobot's get_feature_stats which correctly handles count
                if "images" in key:
                    if data.ndim == 4:
                        # Apply auto-downsample like LeRobot original
                        # This reduces memory usage and matches original stats computation
                        # Downsample each image in the batch: (batch, channels, height, width)
                        batch_size_img = data.shape[0]
                        downsampled_images = []
                        for i in range(batch_size_img):
                            img = data[i]  # (channels, height, width)
                            img_downsampled = auto_downsample_height_width(img)
                            downsampled_images.append(img_downsampled)
                        
                        # Stack back into batch
                        data = np.stack(downsampled_images, axis=0)
                        
                        # Use LeRobot's get_feature_stats with axis=(0,2,3) for per-channel stats
                        # This properly sets count = batch_size (frame count), not pixel count
                        batch_stats = get_feature_stats(data, axis=(0, 2, 3), keepdims=True)
                        # Note: our data is already normalized to [0, 1] by preprocessor
                        image_batch_stats[key].append(batch_stats)
                        if len(image_batch_stats[key]) == 1:  # Log only on first batch
                            logging.info(f"{key}: downsampled to shape={data.shape}, using get_feature_stats with axis=(0,2,3)")
                    else:
                        logging.warning(f"Unexpected image shape for {key}: {data.shape}")
                else:
                    # For action with horizon dimension, only use the first step
                    # This ensures count reflects frame count, not horizon * frames
                    if key == "action" and data.ndim == 3:
                        # data shape: [batch, horizon, action_dim]
                        # Only take the first step: [batch, action_dim]
                        original_shape = data.shape
                        data = data[:, 0, :]
                        if running_stats[key]._count == 0:  # Log only on first batch
                            logging.info(f"{key}: taking first step only, shape {original_shape} -> {data.shape}")
                    
                    # For non-image data, use RunningStats
                    running_stats[key].update(data)

    # Convert stats to dict format matching LeRobot dataset stats.json
    # LeRobot format includes: min, max, mean, std, count, q01, q10, q50, q90, q99
    # For images: statistics are organized as [[[val_ch0]], [[val_ch1]], [[val_ch2]]]
    # For other features: statistics are flat lists [val0, val1, ...]
    
    def format_image_stat_for_json(array: np.ndarray) -> list:
        """
        Format image statistics arrays to match LeRobot JSON format.
        
        Images have shape (3, 1, 1) from get_feature_stats.
        Convert to: [[[value_channel_0]], [[value_channel_1]], [[value_channel_2]]]
        """
        # Squeeze and format
        if array.ndim >= 2:
            array = np.squeeze(array)
        if len(array) == 3:
            return [[[float(array[0])]], [[float(array[1])]], [[float(array[2])]]]
        else:
            return [[[float(v)]] for v in array.flatten()]
    
    def format_vector_stat_for_json(array: np.ndarray) -> list:
        """Format vector statistics as flat lists."""
        return [float(v) for v in array.flatten()]
    
    stats_dict = {}
    
    # Process image statistics using aggregate_feature_stats
    for key, batch_stats_list in image_batch_stats.items():
        if not batch_stats_list:
            logging.warning(f"No batch stats collected for {key}")
            continue
        
        try:
            # Aggregate all batch statistics into a single set of stats
            aggregated = aggregate_feature_stats(batch_stats_list)
            
            # Format for JSON output
            stats_dict[key] = {
                "min": format_image_stat_for_json(aggregated["min"]),
                "max": format_image_stat_for_json(aggregated["max"]),
                "mean": format_image_stat_for_json(aggregated["mean"]),
                "std": format_image_stat_for_json(aggregated["std"]),
                "count": [int(aggregated["count"].item())],  # count is frame count, not pixel count
                "q01": format_image_stat_for_json(aggregated["q01"]),
                "q10": format_image_stat_for_json(aggregated["q10"]),
                "q50": format_image_stat_for_json(aggregated["q50"]),
                "q90": format_image_stat_for_json(aggregated["q90"]),
                "q99": format_image_stat_for_json(aggregated["q99"]),
            }
            logging.info(f"{key}: aggregated from {len(batch_stats_list)} batches, count={stats_dict[key]['count'][0]}")
        except Exception as e:
            logging.warning(f"Could not aggregate statistics for {key}: {e}")
    
    # Process non-image statistics from RunningStats
    for key, stat in running_stats.items():
        try:
            norm_stat = stat.get_statistics()
            
            # Format each statistic according to LeRobot conventions
            stats_dict[key] = {
                "min": format_vector_stat_for_json(norm_stat.min),
                "max": format_vector_stat_for_json(norm_stat.max),
                "mean": format_vector_stat_for_json(norm_stat.mean),
                "std": format_vector_stat_for_json(norm_stat.std),
                "count": [int(norm_stat.count)],  # count is always a single integer in a list
                "q01": format_vector_stat_for_json(norm_stat.q01),
                "q10": format_vector_stat_for_json(norm_stat.q10),
                "q50": format_vector_stat_for_json(norm_stat.q50),
                "q90": format_vector_stat_for_json(norm_stat.q90),
                "q99": format_vector_stat_for_json(norm_stat.q99),
            }
        except Exception as e:
            logging.warning(f"Could not get statistics for {key}: {e}")

    if output_dir is None:
        # Save to current directory as stats.json (like LeRobot datasets)
        output_path = Path("stats.json")
    else:
        output_path = Path(output_dir) / "stats.json"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    logging.info(f"Writing stats to: {output_path}")
    
    # Save as JSON matching LeRobot format
    import json
    with open(output_path, 'w') as f:
        json.dump(stats_dict, f, indent=4)


if __name__ == "__main__":
    main()
