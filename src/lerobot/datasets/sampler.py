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
import logging
from collections.abc import Iterator

import torch

logger = logging.getLogger(__name__)


class EpisodeAwareSampler:
    def __init__(
        self,
        dataset_from_indices: list[int],
        dataset_to_indices: list[int],
        episode_indices_to_use: list | None = None,
        drop_n_first_frames: int = 0,
        drop_n_last_frames: int = 0,
        shuffle: bool = False,
    ):
        """Sampler that optionally incorporates episode boundary information.

        Args:
            dataset_from_indices: List of indices containing the start of each episode in the dataset.
            dataset_to_indices: List of indices containing the end of each episode in the dataset.
            episode_indices_to_use: List of episode indices to use. If None, all episodes are used.
                                    Assumes that episodes are indexed from 0 to N-1.
            drop_n_first_frames: Number of frames to drop from the start of each episode.
            drop_n_last_frames: Number of frames to drop from the end of each episode.
            shuffle: Whether to shuffle the indices.
        """
        if drop_n_first_frames < 0:
            raise ValueError(f"drop_n_first_frames must be >= 0, got {drop_n_first_frames}")
        if drop_n_last_frames < 0:
            raise ValueError(f"drop_n_last_frames must be >= 0, got {drop_n_last_frames}")

        indices = []
        for episode_idx, (start_index, end_index) in enumerate(
            zip(dataset_from_indices, dataset_to_indices, strict=True)
        ):
            if episode_indices_to_use is None or episode_idx in episode_indices_to_use:
                ep_length = end_index - start_index
                if drop_n_first_frames + drop_n_last_frames >= ep_length:
                    logger.warning(
                        "Episode %d has %d frames but drop_n_first_frames=%d and "
                        "drop_n_last_frames=%d removes all frames. Skipping.",
                        episode_idx,
                        ep_length,
                        drop_n_first_frames,
                        drop_n_last_frames,
                    )
                    continue
                indices.extend(range(start_index + drop_n_first_frames, end_index - drop_n_last_frames))

        if not indices:
            raise ValueError(
                "No valid frames remain after applying drop_n_first_frames and drop_n_last_frames. "
                "All episodes were either filtered out or had too few frames."
            )

        self.indices = indices
        self.shuffle = shuffle

    def __iter__(self) -> Iterator[int]:
        if self.shuffle:
            for i in torch.randperm(len(self.indices)):
                yield self.indices[i]
        else:
            for i in self.indices:
                yield i

    def __len__(self) -> int:
        return len(self.indices)


class ActionAwareSampler:
    """Sampler that filters out static frames based on action delta.

    This sampler extends the functionality of EpisodeAwareSampler by adding
    the ability to filter out frames where the action change is below a threshold,
    effectively removing static/idle frames from training.
    """

    def __init__(
        self,
        dataset: LeRobotDataset,
        episode_indices_to_use: list | None = None,
        drop_n_first_frames: int = 0,
        drop_n_last_frames: int = 0,
        action_delta_threshold: float = 1e-5,
        action_key: str = "action",
        shuffle: bool = False,
    ):
        """
        Args:
            dataset: LeRobotDataset instance to sample from.
            episode_indices_to_use: List of episode indices to use. If None, all episodes are used.
            drop_n_first_frames: Number of frames to drop from the start of each episode.
            drop_n_last_frames: Number of frames to drop from the end of each episode.
            action_delta_threshold: Frames where max(abs(action[i+1] - action[i])) < threshold
                                    are considered static and will be filtered out.
            action_key: Key for action in dataset features.
            shuffle: Whether to shuffle the indices.
        """
        self.shuffle = shuffle

        # Get episode boundaries from dataset metadata
        episodes_df = dataset.meta.episodes
        from_indices = episodes_df["dataset_from_index"].tolist()
        to_indices = episodes_df["dataset_to_index"].tolist()

        # Preload action data for filtering
        dataset._ensure_hf_dataset_loaded()
        actions = np.array(dataset.hf_dataset[action_key])

        # Build filtered indices
        self.indices = self._compute_valid_indices(
            from_indices=from_indices,
            to_indices=to_indices,
            actions=actions,
            episode_indices_to_use=episode_indices_to_use,
            drop_n_first_frames=drop_n_first_frames,
            drop_n_last_frames=drop_n_last_frames,
            threshold=action_delta_threshold,
        )

    def _compute_valid_indices(
        self,
        from_indices: list[int],
        to_indices: list[int],
        actions: np.ndarray,
        episode_indices_to_use: list | None,
        drop_n_first_frames: int,
        drop_n_last_frames: int,
        threshold: float,
    ) -> list[int]:
        """Compute valid frame indices by filtering out static frames."""
        valid_indices = []

        for ep_idx, (start, end) in enumerate(zip(from_indices, to_indices, strict=True)):
            if episode_indices_to_use is not None and ep_idx not in episode_indices_to_use:
                continue

            # Apply frame dropping
            start = start + drop_n_first_frames
            end = end - drop_n_last_frames

            # Filter static frames within this episode
            for idx in range(start, end - 1):  # -1 because we compare with next frame
                curr_action = actions[idx]
                next_action = actions[idx + 1]
                delta = np.abs(next_action - curr_action).max()

                if delta >= threshold:
                    valid_indices.append(idx)

            # Always include the last valid frame (can't compute delta for it)
            if end - 1 >= start:
                valid_indices.append(end - 1)

        return valid_indices

    def __iter__(self) -> Iterator[int]:
        if self.shuffle:
            for i in torch.randperm(len(self.indices)):
                yield self.indices[i]
        else:
            yield from self.indices

    def __len__(self) -> int:
        return len(self.indices)
