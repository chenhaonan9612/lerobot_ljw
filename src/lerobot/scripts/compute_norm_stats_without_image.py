#!/usr/bin/env python
"""
Compute normalization statistics using the PI05 processor pipeline (without image/video stats).

This script computes normalization statistics for a dataset using the same
processor pipeline that will be used during training, but only for action and state
features (no image or video statistics).

Usage:
    python src/lerobot/scripts/compute_norm_stats_without_image.py \
        --policy.type=pi05 \
        --dataset.repo_id=tianqirobotic/Pick_Water_V1_Labled \
        --dataset.root=/home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled \
        --policy.repo_id=lerobot/pi05_base \
        --output_dir=/home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled
"""

import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
import tqdm

from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.compute_stats import aggregate_stats, get_feature_stats
from lerobot.datasets.factory import make_dataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    NormalizerProcessorStep,
    ProcessorStep,
    TokenizerProcessorStep,
    TransitionKey,
    UnnormalizerProcessorStep,
)
from lerobot.processor.converters import batch_to_transition
from lerobot.processor.core import EnvTransition
from lerobot.utils.constants import OBS_STATE
from lerobot.utils.utils import init_logging

# Keys to exclude from stats computation
EXCLUDED_KEYS = {"timestamp", "frame_index", "episode_index", "task_index", "index", "task"}


def is_image_key(key: str) -> bool:
    """Check if a feature key corresponds to image/video data."""
    return "image" in key.lower() or "video" in key.lower()


def safe_to_numpy(data) -> np.ndarray | None:
    """Safely convert tensor data to numpy array."""
    try:
        if isinstance(data, torch.Tensor):
            return np.array([data.item()]) if data.numel() == 1 else data.cpu().float().numpy()
        if isinstance(data, (int, float)):
            return np.array([data])
        if isinstance(data, np.ndarray):
            return data.astype(np.float32)
    except Exception:
        pass
    return None


def to_tensor(value):
    """Convert numpy array to tensor if needed."""
    return torch.from_numpy(value) if isinstance(value, np.ndarray) else value


def create_stats_preprocessor(cfg):
    """Create a preprocessor pipeline for stats computation, removing unnecessary steps."""
    preprocessor, _ = make_pre_post_processors(cfg.policy, dataset_stats=None)

    # Steps to remove for stats computation
    steps_to_remove = [
        TokenizerProcessorStep,
        AddBatchDimensionProcessorStep,
        NormalizerProcessorStep,
        UnnormalizerProcessorStep,
    ]

    # Also remove PI05-specific preprocessing steps
    try:
        from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep
        steps_to_remove.append(Pi05PrepareStateTokenizerProcessorStep)
    except ImportError:
        pass

    preprocessor.steps = [s for s in preprocessor.steps if not isinstance(s, tuple(steps_to_remove))]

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
            return isinstance(val[0], (str, np.str_))
        return False

    def transform_features(self, features):
        return features



def _collect_episode_data_with_action_chunk(
    dataset,
    ep_start: int,
    ep_end: int,
    vector_keys: list[str],
    preprocessor,
    action_chunk: int,
) -> dict[str, list]:
    """Collect episode data with action chunk support.

    For each frame i, collects action[i:i+chunk] and computes delta relative
    to state[i] using the preprocessor pipeline.
    """
    ep_data = {key: [] for key in vector_keys}
    ep_len = ep_end - ep_start

    # Load all samples for this episode
    all_samples = []
    for idx in range(ep_start, ep_end):
        try:
            all_samples.append(dataset[idx])
        except Exception as e:
            logging.warning("Error loading sample %d: %s", idx, str(e)[:100])
            all_samples.append(None)

    for i in range(ep_len):
        if all_samples[i] is None:
            continue

        sample = all_samples[i]
        current_state = sample.get(OBS_STATE)
        if current_state is None:
            continue

        current_state = to_tensor(current_state)

        # Collect action chunk with padding
        actions = []
        for j in range(action_chunk):
            if i + j >= ep_len or all_samples[i + j] is None:
                if actions:
                    actions.append(actions[-1].clone())
                else:
                    break
            else:
                action = all_samples[i + j].get("action")
                if action is None:
                    break
                actions.append(to_tensor(action))

        if not actions:
            continue

        # Build sample for processor
        actions_tensor = torch.stack(actions, dim=0)
        sample_for_transition = {
            "action": actions_tensor.unsqueeze(0).float(),
            OBS_STATE: current_state.unsqueeze(0).float(),
        }
        for key, value in sample.items():
            if key not in ("action", OBS_STATE):
                sample_for_transition[key] = to_tensor(value)

        try:
            transition = batch_to_transition(sample_for_transition)
            processed = preprocessor(transition)

            # Extract processed action
            if "action" in vector_keys and TransitionKey.ACTION in processed:
                data = processed[TransitionKey.ACTION]
                if isinstance(data, torch.Tensor):
                    data = data.cpu().float().numpy()
                    if data.ndim == 3 and data.shape[0] == 1:
                        data = data.squeeze(0)
                    for action_in_chunk in data:
                        ep_data["action"].append(action_in_chunk)

            # Extract processed observation state
            if TransitionKey.OBSERVATION in processed:
                obs = processed[TransitionKey.OBSERVATION]
                for key in vector_keys:
                    if not key.startswith("observation.") or is_image_key(key):
                        continue
                    short_key = key[len("observation."):]
                    data = safe_to_numpy(obs.get(key) or obs.get(short_key))
                    if data is not None:
                        ep_data[key].append(data)

        except Exception as e:
            logging.debug("Error processing frame %d: %s", i, str(e)[:100])

    return ep_data


def format_stats_for_json(stats: dict[str, np.ndarray]) -> dict:
    """Format statistics dictionary for JSON serialization."""
    result = {}
    for key, value in stats.items():
        if key == "count":
            result[key] = [int(value.item()) if hasattr(value, 'item') else int(value)]
        else:
            result[key] = [float(v) for v in value.flatten()]
    return result


@parser.wrap()
def main(cfg: TrainPipelineConfig):
    """Compute normalization statistics using the processor pipeline (without image/video)."""
    from lerobot.configs.parser import parse_arg

    # Parse command line args
    output_dir_str = parse_arg("output_dir")
    output_dir = Path(output_dir_str) if output_dir_str else None

    action_chunk_str = parse_arg("action_chunk")
    action_chunk = int(action_chunk_str) if action_chunk_str else 1

    # Use policy chunk_size if action_chunk not specified
    if action_chunk == 1:
        policy_chunk_size = getattr(cfg.policy, "chunk_size", None)
        if policy_chunk_size and policy_chunk_size > 1:
            action_chunk = policy_chunk_size
            logging.info("Using chunk_size=%d from policy config", action_chunk)

    max_episodes = int(os.environ.get("MAX_EPISODES", 0)) or None

    init_logging()

    logging.info("Loading dataset: %s", cfg.dataset.repo_id)
    dataset = make_dataset(cfg)
    logging.info("Dataset size: %d, Action chunk size: %d", len(dataset), action_chunk)

    # Create preprocessor pipeline
    preprocessor = create_stats_preprocessor(cfg)
    preprocessor.to_transition = lambda x: x
    preprocessor.to_output = lambda x: x
    preprocessor.steps.append(RemoveStringsProcessorStep())

    # Get vector feature keys (excluding images/videos and metadata)
    features = dataset.meta.info.get("features", {})
    vector_keys = [k for k in features.keys() if k not in EXCLUDED_KEYS and not is_image_key(k)]
    logging.info("Vector keys to process: %s", vector_keys)

    if not vector_keys:
        logging.error("No vector keys found to process!")
        return

    # Build episode ranges
    # dataset.meta.episodes is a HuggingFace Dataset, access columns directly
    episodes = dataset.meta.episodes
    num_episodes = min(len(episodes), max_episodes) if max_episodes else len(episodes)
    logging.info("Processing %d episodes", num_episodes)

    from_indices = episodes["dataset_from_index"][:num_episodes]
    to_indices = episodes["dataset_to_index"][:num_episodes]
    episode_ranges = [
        (ep_idx, from_idx, to_idx)
        for ep_idx, (from_idx, to_idx) in enumerate(zip(from_indices, to_indices))
        if from_idx is not None and to_idx is not None
    ]

    # Collect stats per episode
    all_episode_stats = []
    for ep_idx, ep_start, ep_end in tqdm.tqdm(episode_ranges, desc="Computing episode stats"):
        if ep_end - ep_start == 0:
            continue

        if action_chunk > 1:
            ep_data = _collect_episode_data_with_action_chunk(
                dataset, ep_start, ep_end, vector_keys, preprocessor, action_chunk
            )
        else:
            ep_data = _collect_episode_data_standard(
                dataset, ep_start, ep_end, vector_keys, preprocessor
            )

        # Compute stats for this episode
        ep_stats = _compute_episode_stats(ep_data, vector_keys, ep_idx)
        if ep_stats:
            all_episode_stats.append(ep_stats)

    logging.info("Collected stats from %d episodes", len(all_episode_stats))

    if not all_episode_stats:
        logging.error("No episode stats collected!")
        return

    # Aggregate and save
    aggregated_stats = aggregate_stats(all_episode_stats)
    for key, stats in aggregated_stats.items():
        logging.info("%s: count=%d, mean shape=%s", key, stats['count'][0], stats['mean'].shape)

    stats_dict = {key: format_stats_for_json(stats) for key, stats in aggregated_stats.items()}

    output_path = Path("stats.json") if output_dir is None else Path(output_dir) / cfg.policy.type / cfg.dataset.repo_id / "stats.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logging.info("Writing stats to: %s", output_path)
    with open(output_path, 'w') as f:
        json.dump(stats_dict, f, indent=4)

    logging.info("Done!")


def _collect_episode_data_standard(
    dataset, ep_start: int, ep_end: int, vector_keys: list[str], preprocessor
) -> dict[str, list]:
    """Collect episode data in standard mode (frame-by-frame)."""
    ep_data = {key: [] for key in vector_keys}

    for idx in range(ep_start, ep_end):
        try:
            sample = dataset[idx]
            sample_for_transition = {k: to_tensor(v) for k, v in sample.items()}
            transition = batch_to_transition(sample_for_transition)
            processed = preprocessor(transition)

            # Extract processed action
            if "action" in vector_keys and TransitionKey.ACTION in processed:
                data = safe_to_numpy(processed[TransitionKey.ACTION])
                if data is not None:
                    ep_data["action"].append(data)

            # Extract processed observation state
            if TransitionKey.OBSERVATION in processed:
                obs = processed[TransitionKey.OBSERVATION]
                for key in vector_keys:
                    if not key.startswith("observation.") or is_image_key(key):
                        continue
                    short_key = key[len("observation."):]
                    data = safe_to_numpy(obs.get(key) or obs.get(short_key))
                    if data is not None:
                        ep_data[key].append(data)

        except Exception as e:
            logging.warning("Error loading sample %d: %s", idx, str(e)[:200])

    return ep_data


def _compute_episode_stats(ep_data: dict[str, list], vector_keys: list[str], ep_idx: int) -> dict:
    """Compute statistics for a single episode."""
    ep_stats = {}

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
                logging.debug("Found NaN/Inf in %s, applying nan_to_num", key)
                data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

            ep_stats[key] = get_feature_stats(data, axis=0, keepdims=data.ndim == 1)
            logging.info("Episode %d - %s: shape=%s, mean=%s",
                        ep_idx, key, data.shape, ep_stats[key]["mean"].flatten()[:3])

        except Exception as e:
            logging.warning("Error computing stats for %s in episode %d: %s", key, ep_idx, str(e)[:200])

    return ep_stats


if __name__ == "__main__":
    main()
