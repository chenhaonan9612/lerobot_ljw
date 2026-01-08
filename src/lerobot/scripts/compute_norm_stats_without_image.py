#!/usr/bin/env python
"""
Compute normalization statistics using the PI05 processor pipeline (without image/video stats).

This script computes normalization statistics for a dataset using the same
processor pipeline that will be used during training, but only for action and state
features (no image or video statistics). This ensures that:
1. Dimension selection is applied correctly (e.g., action[7:], state[:7])
2. Absolute to relative action conversion is applied
3. Stats are computed on the correctly preprocessed data
4. Only vector features (action, state) are processed

Usage:
    python src/lerobot/scripts/compute_norm_stats_without_image.py \
        --policy.type=pi05 \
        --dataset.repo_id=tianqirobotic/Pick_Water_V1_Labled \
        --dataset.root=/path/to/dataset \
        --policy.repo_id=lerobot/pi05_base \
        --output_dir=/path/to/output
"""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tqdm

from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.compute_stats import (
    aggregate_stats,
    get_feature_stats,
)
from lerobot.datasets.factory import make_dataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    TokenizerProcessorStep,
    NormalizerProcessorStep,
    UnnormalizerProcessorStep,
    ProcessorStep,
    TransitionKey,
)
from lerobot.processor.converters import batch_to_transition
from lerobot.utils.constants import OBS_STATE, OBS_IMAGE
from lerobot.utils.utils import init_logging
from lerobot.processor.core import EnvTransition

def is_image_key(key: str) -> bool:
    """Check if a feature key corresponds to image/video data."""
    return "image" in key.lower() or "video" in key.lower()


def create_stats_preprocessor(cfg):
    """
    Create a preprocessor pipeline for stats computation.

    This creates a pipeline based on the policy's preprocessor but removes
    steps that are not needed for stats computation:
    - Tokenizer (not needed, we just need numeric stats)
    - Normalizer (we're computing the stats, not applying them)
    - AddBatchDimension (we process single samples)

    For PI05 specifically, we keep:
    - RenameObservationsProcessorStep
    - DimensionSelectorProcessorStep (selects action[7:], state[:7])
    - AbsoluteToRelativeActionProcessorStep (converts to relative actions)
    """
    preprocessor, _ = make_pre_post_processors(
        cfg.policy,
        dataset_stats=None,
    )

    # Remove steps that are not needed for stats computation
    steps_to_remove = (
        TokenizerProcessorStep,
        AddBatchDimensionProcessorStep,
        NormalizerProcessorStep,
        UnnormalizerProcessorStep,
    )

    # Also remove PI05-specific preprocessing steps that are not needed
    try:
        from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
        steps_to_remove = (*steps_to_remove, Pi05PrepareStateTokenizerProcessorStep)
    except ImportError:
        pass

    filtered_steps = []
    for step in preprocessor.steps:
        if isinstance(step, steps_to_remove):
            continue
        filtered_steps.append(step)

    preprocessor.steps = filtered_steps

    logging.info("Processor pipeline for stats computation:")
    for i, step in enumerate(preprocessor.steps):
        logging.info("  %d. %s", i + 1, step.__class__.__name__)

    return preprocessor


class RemoveStringsProcessorStep(ProcessorStep):
    """Remove string fields from transition to avoid issues during stats computation."""

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()
        for key in list(transition.keys()):
            val = transition[key]
            if self._is_string(val):
                del transition[key]
            elif isinstance(val, dict):
                for subkey in list(val.keys()):
                    if self._is_string(val[subkey]):
                        del val[subkey]
        return transition

    def _is_string(self, val) -> bool:
        if isinstance(val, str):
            return True
        if isinstance(val, (list, tuple, np.ndarray)) and len(val) > 0:
            first = val[0]
            if isinstance(first, (str, np.str_)):
                return True
        return False

    def transform_features(self, features):
        return features


def safe_convert_tensor(data):
    """Safely convert tensor data to numpy array."""
    try:
        if isinstance(data, torch.Tensor):
            if data.numel() == 1:
                return np.array([data.item()])
            else:
                return data.cpu().float().numpy()
        elif isinstance(data, (int, float)):
            return np.array([data])
        elif isinstance(data, np.ndarray):
            return data.astype(np.float32)
        else:
            return None
    except Exception:
        return None


def format_stats_for_json(stats: dict[str, np.ndarray]) -> dict:
    """Format statistics dictionary for JSON serialization."""
    result = {}

    for key, value in stats.items():
        if key == "count":
            if hasattr(value, 'item'):
                result[key] = [int(value.item())]
            else:
                result[key] = [int(value)]
        else:
            result[key] = [float(v) for v in value.flatten()]

    return result


@parser.wrap()
def main(
    cfg: TrainPipelineConfig,
):
    """
    Compute normalization statistics using the processor pipeline (without image/video).

    Args:
        cfg: Training pipeline configuration

    Command-line args:
        output_dir: Output directory for stats.json (e.g. --output_dir=/path/to/output)

    Environment variables:
        MAX_EPISODES: Maximum number of episodes to process (for testing)
    """
    from lerobot.configs.parser import parse_arg

    # Parse output_dir from command line args manually
    output_dir_str = parse_arg("output_dir")
    output_dir = Path(output_dir_str) if output_dir_str else None

    import os
    max_episodes = int(os.environ.get("MAX_EPISODES", 0)) or None

    init_logging()

    logging.info("Loading dataset: %s", cfg.dataset.repo_id)
    dataset = make_dataset(cfg)
    dataset_len = len(dataset)

    logging.info("Dataset size: %d", dataset_len)

    # Create preprocessor pipeline for stats computation
    preprocessor = create_stats_preprocessor(cfg)

    # Set to_transition to identity function since we already pass EnvTransition
    preprocessor.to_transition = lambda x: x
    preprocessor.to_output = lambda x: x

    # Add RemoveStringsProcessorStep to handle string fields
    preprocessor.steps.append(RemoveStringsProcessorStep())

    # Get feature keys from dataset
    logging.info("Getting feature information from dataset...")
    features = dataset.meta.info.get("features", {})

    # Determine feature keys to process - only vector keys (action, state), no images/videos
    excluded_keys = {"timestamp", "frame_index", "episode_index", "task_index", "index", "task"}
    all_feature_keys = [k for k in features.keys() if k not in excluded_keys]

    # Filter out image/video keys
    vector_keys = [k for k in all_feature_keys if not is_image_key(k)]

    logging.info("Vector keys to process (excluding images/videos): %s", vector_keys)

    if not vector_keys:
        logging.error("No vector keys found to process!")
        return

    # Get episode info
    episodes = dataset.meta.episodes
    num_episodes = len(episodes)

    # Limit episodes if max_episodes is specified
    if max_episodes is not None and max_episodes > 0:
        num_episodes = min(num_episodes, max_episodes)
        logging.info("Limiting to %d episodes (max_episodes=%d)", num_episodes, max_episodes)

    logging.info("Processing %d episodes", num_episodes)

    # Build episode boundaries
    episode_ranges = []
    for ep_idx in range(num_episodes):
        ep_info = episodes[ep_idx]
        ep_start = ep_info.get("dataset_from_index", None)
        ep_end = ep_info.get("dataset_to_index", None)
        if ep_start is not None and ep_end is not None:
            episode_ranges.append((ep_idx, ep_start, ep_end))

    logging.info("Computing per-episode statistics with processor pipeline...")

    # Collect stats per episode
    all_episode_stats = []

    for ep_idx, ep_start, ep_end in tqdm.tqdm(episode_ranges, desc="Computing episode stats"):
        ep_len = ep_end - ep_start
        if ep_len == 0:
            continue

        # Collect data for this episode
        ep_data = {key: [] for key in vector_keys}
        error_count = 0
        success_count = 0

        for idx in range(ep_start, ep_end):
            try:
                sample = dataset[idx]

                # Apply processor pipeline to transform data
                # This includes: dimension selection, absolute-to-relative conversion
                # Convert dataset sample to EnvTransition format using batch_to_transition
                # Note: batch_to_transition expects torch.Tensor for action, so convert if needed
                sample_for_transition = {}
                for key, value in sample.items():
                    if isinstance(value, np.ndarray):
                        sample_for_transition[key] = torch.from_numpy(value)
                    else:
                        sample_for_transition[key] = value
                transition = batch_to_transition(sample_for_transition)
                # Apply processor
                processed_transition = preprocessor(transition)

                # Extract processed action
                if "action" in vector_keys and TransitionKey.ACTION in processed_transition:
                    data = safe_convert_tensor(processed_transition[TransitionKey.ACTION])
                    if data is not None:
                        ep_data["action"].append(data)
                        success_count += 1

                # Extract processed observation state (not images)
                # Note: batch_to_transition preserves full "observation.xxx" keys
                if TransitionKey.OBSERVATION in processed_transition:
                    obs = processed_transition[TransitionKey.OBSERVATION]
                    for key in vector_keys:
                        if key.startswith("observation.") and not is_image_key(key):
                            # Try the full key first (e.g., "observation.state")
                            # Then try the shortened key (e.g., "state")
                            if key in obs:
                                data = safe_convert_tensor(obs[key])
                            elif key[len("observation."):] in obs:
                                data = safe_convert_tensor(obs[key[len("observation."):]])
                            else:
                                continue
                            if data is not None:
                                ep_data[key].append(data)
                                success_count += 1

            except Exception as e:
                error_count += 1
                logging.warning("Error loading sample %d: %s", idx, str(e)[:200])
                import traceback
                logging.debug(traceback.format_exc())
                continue

        logging.debug("Episode %d: %d samples processed, %d errors",
                     ep_idx, success_count // len(vector_keys) if vector_keys else 0, error_count)

        # Compute stats for this episode
        ep_stats = {}

        # Process vector keys
        for key in vector_keys:
            if not ep_data[key]:
                logging.warning("Episode %d: No data collected for %s", ep_idx, key)
                continue

            try:
                shapes = [d.shape for d in ep_data[key]]
                if len(set(shapes)) > 1:
                    logging.debug("Inconsistent shapes for %s: %s", key, shapes[:3])
                    continue

                data = np.stack(ep_data[key], axis=0)

                # Handle action horizon dimension if present
                if key == "action" and data.ndim == 3:
                    data = data[:, 0, :]

                # Replace NaN/Inf
                if np.any(np.isnan(data)) or np.any(np.isinf(data)):
                    logging.debug("Found NaN/Inf in vector feature %s, applying nan_to_num", key)
                    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

                keepdims = data.ndim == 1
                ep_stats[key] = get_feature_stats(data, axis=0, keepdims=keepdims)

                # Log the shape after processing
                logging.info("Episode %d - %s: shape=%s, mean=%s",
                            ep_idx, key, data.shape, ep_stats[key]["mean"].flatten()[:3])

            except Exception as e:
                logging.warning("Error computing stats for %s in episode %d: %s", key, ep_idx, str(e)[:200])
                continue

        if ep_stats:
            all_episode_stats.append(ep_stats)
        else:
            logging.warning("Episode %d: No stats computed", ep_idx)

    logging.info("Collected stats from %d episodes", len(all_episode_stats))

    # Aggregate all episode stats
    if not all_episode_stats:
        logging.error("No episode stats collected!")
        return

    aggregated_stats = aggregate_stats(all_episode_stats)

    # Log the aggregated stats
    for key, stats in aggregated_stats.items():
        logging.info("%s: count=%d, mean shape=%s", key, stats['count'][0], stats['mean'].shape)

    # Format for JSON output
    stats_dict = {}
    for key, stats in aggregated_stats.items():
        stats_dict[key] = format_stats_for_json(stats)

    # Save to JSON
    if output_dir is None:
        output_path = Path("stats.json")
    else:
        output_path = Path(output_dir) / cfg.policy.type / cfg.dataset.repo_id / "stats.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    logging.info("Writing stats to: %s", output_path)
    with open(output_path, 'w') as f:
        json.dump(stats_dict, f, indent=4)

    logging.info("Done!")


if __name__ == "__main__":
    main()
