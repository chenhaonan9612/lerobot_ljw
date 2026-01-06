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
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor import EnvTransition, ProcessorStep
from lerobot.utils import normalize
from lerobot.utils.utils import init_logging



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
) -> tuple[torch.utils.data.DataLoader, int]:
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

    def collate_fn(batch):
        # Stack the batch first (dataset returns individual items)
        # We assume batch is a list of dicts
        # We use a simplified stacking here similar to standard collate, but preserving dict structure
        stacked_batch = {}
        if not batch:
            return stacked_batch
            
        for key in batch[0].keys():
            # Skip strings or non-stackable types if necessary
            # For lists of strings (like 'task'), we keep them as list
            if isinstance(batch[0][key], str):
                stacked_batch[key] = [item[key] for item in batch]
            elif isinstance(batch[0][key], (int, float, np.ndarray, torch.Tensor)):
                # Convert to tensor if not already
                 val_list = [item[key] for item in batch]
                 if isinstance(val_list[0], np.ndarray):
                     val_list = [torch.from_numpy(v) for v in val_list]
                 elif isinstance(val_list[0], (int, float)):
                     val_list = [torch.tensor(v) for v in val_list]
                 stacked_batch[key] = torch.stack(val_list)
            else:
                # Fallback for other types
                stacked_batch[key] = [item[key] for item in batch]
        
        # Apply preprocessor
        # The preprocessor expects a dict of tensors (batch)
        return preprocessor(stacked_batch)

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        collate_fn=collate_fn,
        drop_last=False,
    )

    return data_loader, num_batches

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
    data_loader, num_batches = create_torch_dataloader(
        cfg,
        batch_size=batch_size,
        num_workers=num_workers,
        max_frames=max_frames,
    )

    # Determine keys to compute stats for from the policy features
    # We want to compute stats for keys that are expected by the policy inputs/outputs
    # after preprocessing (e.g. 'observation.state', 'action', etc.)
    # Note: The preprocessor might rename keys (e.g. 'observation.images.laptop' -> 'observation.images.laptop')
    # We collect all feature keys from policy config.
    keys = []
    if cfg.policy.input_features:
        keys.extend(list(cfg.policy.input_features.keys()))
    if cfg.policy.output_features:
        keys.extend(list(cfg.policy.output_features.keys()))
    keys = list(set(keys))

    logging.info(f"Computing stats for keys: {keys}")
    stats = {key: normalize.RunningStats() for key in keys}

    for batch in tqdm.tqdm(data_loader, total=num_batches, desc="Computing stats"):
        for key in keys:
            if key in batch:
                data = batch[key]
                # RunningStats expects numpy array
                if isinstance(data, torch.Tensor):
                    data = data.cpu().float().numpy()
                elif isinstance(data, list):
                    # Skip lists (e.g. text tasks)
                    continue
                
                # Check for NaNs or Infs
                if np.any(np.isnan(data)) or np.any(np.isinf(data)):
                    logging.warning(f"Found NaN/Inf in {key}, skipping batch stats update for this key.")
                    continue

                stats[key].update(data)

    norm_stats = {}
    for key, stat in stats.items():
        try:
            norm_stats[key] = stat.get_statistics()
        except Exception as e:
            logging.warning(f"Could not get statistics for {key}: {e}")

    if output_dir is None:
        # Default output directory logic
        output_dir = Path("stats") / cfg.dataset.repo_id.split("/")[-1]
    
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir 
    logging.info(f"Writing stats to: {output_path}")
    normalize.save(output_path, norm_stats)


if __name__ == "__main__":
    main()
