#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
from datasets import Dataset

from lerobot.datasets.push_dataset_to_hub.utils import calculate_episode_data_index
from lerobot.datasets.sampler import ActionAwareSampler, EpisodeAwareSampler
from lerobot.datasets.utils import (
    hf_transform_to_torch,
)


def test_drop_n_first_frames():
    dataset = Dataset.from_dict(
        {
            "timestamp": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "index": [0, 1, 2, 3, 4, 5],
            "episode_index": [0, 0, 1, 2, 2, 2],
        },
    )
    dataset.set_transform(hf_transform_to_torch)
    episode_data_index = calculate_episode_data_index(dataset)
    sampler = EpisodeAwareSampler(episode_data_index["from"], episode_data_index["to"], drop_n_first_frames=1)
    assert sampler.indices == [1, 4, 5]
    assert len(sampler) == 3
    assert list(sampler) == [1, 4, 5]


def test_drop_n_last_frames():
    dataset = Dataset.from_dict(
        {
            "timestamp": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "index": [0, 1, 2, 3, 4, 5],
            "episode_index": [0, 0, 1, 2, 2, 2],
        },
    )
    dataset.set_transform(hf_transform_to_torch)
    episode_data_index = calculate_episode_data_index(dataset)
    sampler = EpisodeAwareSampler(episode_data_index["from"], episode_data_index["to"], drop_n_last_frames=1)
    assert sampler.indices == [0, 3, 4]
    assert len(sampler) == 3
    assert list(sampler) == [0, 3, 4]


def test_episode_indices_to_use():
    dataset = Dataset.from_dict(
        {
            "timestamp": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "index": [0, 1, 2, 3, 4, 5],
            "episode_index": [0, 0, 1, 2, 2, 2],
        },
    )
    dataset.set_transform(hf_transform_to_torch)
    episode_data_index = calculate_episode_data_index(dataset)
    sampler = EpisodeAwareSampler(
        episode_data_index["from"], episode_data_index["to"], episode_indices_to_use=[0, 2]
    )
    assert sampler.indices == [0, 1, 3, 4, 5]
    assert len(sampler) == 5
    assert list(sampler) == [0, 1, 3, 4, 5]


def test_shuffle():
    dataset = Dataset.from_dict(
        {
            "timestamp": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "index": [0, 1, 2, 3, 4, 5],
            "episode_index": [0, 0, 1, 2, 2, 2],
        },
    )
    dataset.set_transform(hf_transform_to_torch)
    episode_data_index = calculate_episode_data_index(dataset)
    sampler = EpisodeAwareSampler(episode_data_index["from"], episode_data_index["to"], shuffle=False)
    assert sampler.indices == [0, 1, 2, 3, 4, 5]
    assert len(sampler) == 6
    assert list(sampler) == [0, 1, 2, 3, 4, 5]
    sampler = EpisodeAwareSampler(episode_data_index["from"], episode_data_index["to"], shuffle=True)
    assert sampler.indices == [0, 1, 2, 3, 4, 5]
    assert len(sampler) == 6
    assert set(sampler) == {0, 1, 2, 3, 4, 5}


def _create_mock_dataset(actions: list, episode_indices: list) -> MagicMock:
    """Helper to create a mock LeRobotDataset for testing ActionAwareSampler."""
    mock_dataset = MagicMock()

    # Calculate episode boundaries
    hf_dataset = Dataset.from_dict(
        {
            "episode_index": episode_indices,
            "action": actions,
        }
    )
    episode_data_index = calculate_episode_data_index(hf_dataset)

    # Setup mock metadata
    mock_dataset.meta.episodes = pd.DataFrame(
        {
            "dataset_from_index": episode_data_index["from"].tolist(),
            "dataset_to_index": episode_data_index["to"].tolist(),
        }
    )

    # Setup mock hf_dataset
    mock_dataset.hf_dataset = hf_dataset
    mock_dataset._ensure_hf_dataset_loaded = MagicMock()

    return mock_dataset


def test_action_aware_sampler_filters_static_frames():
    """Test that static frames (where action delta < threshold) are filtered out."""
    # Actions: frame 0->1 has delta, 1->2 is static, 2->3 has delta
    actions = [
        [0.0, 0.0],  # frame 0
        [1.0, 1.0],  # frame 1: delta from 0 = 1.0 (keep frame 0)
        [1.0, 1.0],  # frame 2: delta from 1 = 0.0 (filter frame 1)
        [2.0, 2.0],  # frame 3: delta from 2 = 1.0 (keep frame 2)
    ]
    episode_indices = [0, 0, 0, 0]

    mock_dataset = _create_mock_dataset(actions, episode_indices)
    sampler = ActionAwareSampler(
        mock_dataset,
        action_delta_threshold=1e-5,
        shuffle=False,
    )

    # Frame 0: delta to frame 1 is 1.0 >= threshold -> keep
    # Frame 1: delta to frame 2 is 0.0 < threshold -> filter
    # Frame 2: delta to frame 3 is 1.0 >= threshold -> keep
    # Frame 3: last frame -> always keep
    assert sampler.indices == [0, 2, 3]
    assert len(sampler) == 3


def test_action_aware_sampler_with_multiple_episodes():
    """Test filtering across multiple episodes."""
    actions = [
        # Episode 0: all moving
        [0.0],  # frame 0
        [1.0],  # frame 1
        # Episode 1: static
        [0.0],  # frame 2
        [0.0],  # frame 3
        # Episode 2: moving
        [0.0],  # frame 4
        [1.0],  # frame 5
    ]
    episode_indices = [0, 0, 1, 1, 2, 2]

    mock_dataset = _create_mock_dataset(actions, episode_indices)
    sampler = ActionAwareSampler(
        mock_dataset,
        action_delta_threshold=1e-5,
        shuffle=False,
    )

    # Episode 0: frame 0 (delta=1.0, keep), frame 1 (last, keep)
    # Episode 1: frame 2 (delta=0.0, filter), frame 3 (last, keep)
    # Episode 2: frame 4 (delta=1.0, keep), frame 5 (last, keep)
    assert sampler.indices == [0, 1, 3, 4, 5]


def test_action_aware_sampler_with_drop_frames():
    """Test that drop_n_first/last_frames works with action filtering."""
    actions = [
        [0.0],  # frame 0
        [1.0],  # frame 1
        [2.0],  # frame 2
        [3.0],  # frame 3
    ]
    episode_indices = [0, 0, 0, 0]

    mock_dataset = _create_mock_dataset(actions, episode_indices)
    sampler = ActionAwareSampler(
        mock_dataset,
        drop_n_first_frames=1,
        drop_n_last_frames=1,
        action_delta_threshold=1e-5,
        shuffle=False,
    )

    # After dropping: only frames 1, 2 remain
    # Frame 1: delta to frame 2 is 1.0 >= threshold -> keep
    # Frame 2: last valid frame -> keep
    assert sampler.indices == [1, 2]


def test_action_aware_sampler_with_episode_filter():
    """Test that episode_indices_to_use works correctly."""
    actions = [
        [0.0],  # frame 0, ep 0
        [1.0],  # frame 1, ep 0
        [0.0],  # frame 2, ep 1
        [1.0],  # frame 3, ep 1
    ]
    episode_indices = [0, 0, 1, 1]

    mock_dataset = _create_mock_dataset(actions, episode_indices)
    sampler = ActionAwareSampler(
        mock_dataset,
        episode_indices_to_use=[1],  # Only use episode 1
        action_delta_threshold=1e-5,
        shuffle=False,
    )

    # Only episode 1: frames 2, 3
    # Frame 2: delta=1.0 -> keep
    # Frame 3: last -> keep
    assert sampler.indices == [2, 3]


def test_action_aware_sampler_shuffle():
    """Test that shuffle works correctly."""
    actions = [[float(i)] for i in range(6)]
    episode_indices = [0] * 6

    mock_dataset = _create_mock_dataset(actions, episode_indices)
    sampler = ActionAwareSampler(
        mock_dataset,
        action_delta_threshold=1e-5,
        shuffle=True,
    )

    # All frames have delta=1.0, so all are kept
    assert len(sampler) == 6
    assert set(sampler) == {0, 1, 2, 3, 4, 5}
