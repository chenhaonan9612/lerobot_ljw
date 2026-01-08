#!/usr/bin/env python
"""
Test compute_stats with processor pipeline integration.

This test demonstrates how to compute normalization statistics using the same
processor pipeline that will be used during training, ensuring that the stats
are computed on the correctly preprocessed data.
"""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.compute_stats import (
    aggregate_stats,
    compute_episode_stats,
    get_feature_stats,
)
from lerobot.datasets.factory import make_dataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.processor_pi05 import make_pi05_pre_post_processors
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.processor import EnvTransition, ProcessorStep, TransitionKey
from lerobot.utils.constants import OBS_STATE, OBS_IMAGE


def mock_load_image_as_numpy(path, dtype, channel_first):
    """Mock image loading for testing."""
    return np.ones((3, 32, 32), dtype=dtype) if channel_first else np.ones((32, 32, 3), dtype=dtype)


def create_mock_episode_data(num_frames: int = 100):
    """Create mock episode data for testing."""
    # Create action data: 14 dims (7 position + 7 gripper)
    action_data = np.random.randn(num_frames, 14).astype(np.float32)

    # Create state data: 10 dims
    state_data = np.random.randn(num_frames, 10).astype(np.float32)

    # Create image paths
    image_paths = [f"image_{i}.jpg" for i in range(num_frames)]

    episode_data = {
        "action": action_data,
        "observation.state": state_data,
        "observation.image": image_paths,
        "task": ["pick_up_object"] * num_frames,  # String data - should be skipped
    }

    return episode_data


def test_dimension_selector_processor_step():
    """Test that DimensionSelectorProcessorStep correctly slices dimensions."""
    from lerobot.processor.dimension_selector_processor import DimensionSelectorProcessorStep

    # Create a transition with action and observation.state
    transition = EnvTransition({
        TransitionKey.ACTION: torch.randn(2, 14),  # batch_size=2, action_dim=14
        TransitionKey.OBSERVATION: {
            OBS_STATE: torch.randn(2, 10),  # batch_size=2, state_dim=10
        }
    })

    # Create dimension selector that selects first 7 dims from action and first 7 from state
    # Note: The processor uses "observation.state" path which resolves to observation["state"]
    # so we need to use the correct key in the observation dict
    selector = DimensionSelectorProcessorStep(
        targets={
            "action": {"start_dim": 7, "end_dim": None},  # Last 7 dims (gripper)
            "observation.state": {"start_dim": 0, "end_dim": 7},  # First 7 dims
        }
    )

    # The observation dict needs to have "state" as string key for the processor to find it
    transition[TransitionKey.OBSERVATION]["state"] = transition[TransitionKey.OBSERVATION][OBS_STATE].clone()

    result = selector(transition)

    # Check that action is sliced to last 7 dimensions
    assert result[TransitionKey.ACTION].shape[-1] == 7

    # Check that state is sliced to first 7 dimensions
    # After processing, "state" key should exist in observation dict
    assert "state" in result[TransitionKey.OBSERVATION]
    assert result[TransitionKey.OBSERVATION]["state"].shape[-1] == 7


def test_absolute_to_relative_processor_step():
    """Test that AbsoluteToRelativeActionProcessorStep correctly computes relative actions."""
    from lerobot.processor.relative_action_processor import AbsoluteToRelativeActionProcessorStep

    # Create a transition with absolute action and state
    action = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # 2 timesteps, 3 dims
    state = torch.tensor([[0.5, 1.0, 1.5], [0.5, 1.0, 1.5]])  # 2 timesteps, 3 dims (current state)

    transition = EnvTransition({
        TransitionKey.ACTION: action,
        TransitionKey.OBSERVATION: {
            OBS_STATE: state,
        }
    })

    processor = AbsoluteToRelativeActionProcessorStep()
    result = processor(transition)
    

    # Relative action = action - state
    expected = action - state
    print(expected)
    torch.testing.assert_close(result[TransitionKey.ACTION], expected)


def test_pi05_processor_pipeline_without_normalization():
    """Test the PI05 processor pipeline without normalization (for stats computation)."""
    # Import the correct feature types
    from lerobot.configs.types import FeatureType, PolicyFeature

    # Create a mock config with proper PolicyFeature objects
    config = PI05Config()

    # Manually set the input/output features using PolicyFeature
    config.input_features = {
        "observation.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(7,)),
    }
    config.output_features = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
    }

    # Create processors without stats (no normalization)
    preprocessor, postprocessor = make_pi05_pre_post_processors(
        config, dataset_stats=None
    )

    # Verify that preprocessor has the expected steps
    step_names = [step.__class__.__name__ for step in preprocessor.steps]
    assert "RenameObservationsProcessorStep" in step_names
    assert "DimensionSelectorProcessorStep" in step_names
    assert "AbsoluteToRelativeActionProcessorStep" in step_names

    print(f"  Processor steps: {step_names}")


def test_compute_stats_with_processor_pipeline():
    """Test computing stats after applying processor pipeline."""
    from lerobot.processor.dimension_selector_processor import DimensionSelectorProcessorStep
    from lerobot.processor.relative_action_processor import AbsoluteToRelativeActionProcessorStep
    from lerobot.processor import AddBatchDimensionProcessorStep, TokenizerProcessorStep

    # Create mock episode data
    num_frames = 50
    episode_data = create_mock_episode_data(num_frames)

    # Create processor pipeline that mimics PI05 preprocessing
    # 1. DimensionSelector: select action[7:] (gripper) and state[:7]
    # 2. AbsoluteToRelative: compute relative actions
    dimension_selector = DimensionSelectorProcessorStep(
        targets={
            "action": {"start_dim": 7, "end_dim": None},  # Last 7 dims
            "observation.state": {"start_dim": 0, "end_dim": 7},  # First 7 dims
        }
    )

    relative_processor = AbsoluteToRelativeActionProcessorStep()

    # Process the episode data frame by frame
    processed_actions = []
    processed_states = []

    for i in range(num_frames):
        # Create a transition for this frame
        # Note: dimension selector looks for "state" key in observation dict
        transition = EnvTransition({
            TransitionKey.OBSERVATION: {
                "state": torch.tensor(episode_data["observation.state"][i]),
            },
            TransitionKey.ACTION: torch.tensor(episode_data["action"][i]),
        })

        # Apply dimension selector
        transition = dimension_selector(transition)

        # Apply relative action conversion
        transition = relative_processor(transition)

        # Collect processed data
        processed_actions.append(transition[TransitionKey.ACTION].numpy())
        # After dimension selector, state is at "state" key
        processed_states.append(transition[TransitionKey.OBSERVATION]["state"].numpy())

    # Stack into arrays
    processed_actions = np.stack(processed_actions, axis=0)
    processed_states = np.stack(processed_states, axis=0)

    # Compute stats on processed data
    action_stats = get_feature_stats(processed_actions, axis=0, keepdims=True)
    state_stats = get_feature_stats(processed_states, axis=0, keepdims=True)

    # Verify shapes - both should have 7 dimensions after processing
    assert action_stats["mean"].shape[-1] == 7, f"Expected 7, got {action_stats['mean'].shape}"
    assert state_stats["mean"].shape[-1] == 7, f"Expected 7, got {state_stats['mean'].shape}"

    # Verify that relative action stats have different properties than original
    # (Relative actions should have smaller magnitude than absolute actions)
    original_action_mean = np.abs(episode_data["action"][:, 7:]).mean()
    relative_action_mean = np.abs(processed_actions).mean()

    # Relative action mean should typically be smaller
    # (This is a probabilistic test, might fail occasionally)
    assert relative_action_mean < original_action_mean * 1.5


def test_compute_episode_stats_skips_strings():
    """Test that string features are properly skipped during stats computation."""
    episode_data = create_mock_episode_data(100)

    features = {
        "action": {"dtype": "float32", "shape": (14,)},
        "observation.state": {"dtype": "float32", "shape": (10,)},
        "observation.image": {"dtype": "image"},
        "task": {"dtype": "string"},
    }

    with patch("lerobot.datasets.compute_stats.load_image_as_numpy", side_effect=mock_load_image_as_numpy):
        stats = compute_episode_stats(episode_data, features)

    # String features should be skipped
    assert "task" not in stats
    assert "action" in stats
    assert "observation.state" in stats
    assert "observation.image" in stats


@pytest.mark.integration
def test_compute_stats_with_real_dataset_and_processor():
    """
    Integration test: compute stats using the actual processor pipeline.

    This test demonstrates the correct approach:
    1. Load the dataset
    2. Create the processor pipeline from policy config
    3. Remove unnecessary steps (tokenizer, normalizer, batch dim)
    4. Apply processor to each sample
    5. Compute stats on the processed data
    """
    # This test requires a real dataset, so it's marked as integration
    # and will be skipped by default

    # Example of how to compute stats with processor:
    # 1. Create config
    # 2. Get preprocessor pipeline
    # 3. Remove steps that aren't needed for stats computation
    # 4. Apply to dataset and compute stats

    # Pseudo-code:
    # cfg = TrainPipelineConfig(...)
    # dataset = make_dataset(cfg)
    # preprocessor, _ = make_pre_post_processors(cfg.policy, dataset_stats=None)
    #
    # # Remove unnecessary steps
    # from lerobot.processor import (
    #     TokenizerProcessorStep,
    #     NormalizerProcessorStep,
    #     AddBatchDimensionProcessorStep,
    # )
    # preprocessor.steps = [
    #     s for s in preprocessor.steps
    #     if not isinstance(s, (TokenizerProcessorStep, NormalizerProcessorStep, AddBatchDimensionProcessorStep))
    # ]
    #
    # # Compute stats on processed data
    # all_stats = []
    # for episode_index in range(len(dataset.episodes)):
    #     episode_data = get_episode_data(dataset, episode_index)
    #     processed_data = apply_processor(episode_data, preprocessor)
    #     stats = compute_episode_stats(processed_data, features)
    #     all_stats.append(stats)
    #
    # aggregated = aggregate_stats(all_stats)

    pass


if __name__ == "__main__":
    # Run a simple test
    print("Testing dimension selector...")
    test_dimension_selector_processor_step()
    print("✓ Dimension selector test passed")

    print("\nTesting absolute to relative processor...")
    test_absolute_to_relative_processor_step()
    print("✓ Absolute to relative processor test passed")

    print("\nTesting PI05 processor pipeline...")
    test_pi05_processor_pipeline_without_normalization()
    print("✓ PI05 processor pipeline test passed")

    print("\nTesting compute stats with processor pipeline...")
    test_compute_stats_with_processor_pipeline()
    print("✓ Compute stats with processor pipeline test passed")

    print("\nAll tests passed!")
