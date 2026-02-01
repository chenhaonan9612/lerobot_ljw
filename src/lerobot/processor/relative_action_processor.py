#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

"""
Relative Action Processor

This module provides processor steps for converting between absolute and relative actions.
Relative actions are computed as the difference between the target action and the current state.

Formula: relative_action = absolute_action - current_state

This is useful for training policies that predict state-relative actions rather than
absolute positions/configurations.
"""

from dataclasses import dataclass, field
from typing import Any

import torch

from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.utils.constants import OBS_STATE

from .core import EnvTransition, PolicyAction, TransitionKey
from .pipeline import ProcessorStep, ProcessorStepRegistry


@dataclass
@ProcessorStepRegistry.register(name="absolute_to_relative_action")
class AbsoluteToRelativeActionProcessorStep(ProcessorStep):
    """
    Converts absolute actions to relative actions based on the current observation state.

    This processor step computes relative actions by subtracting the current state from
    the target action. This is useful when training policies that should learn to predict
    delta/relative movements rather than absolute positions.

    Formula: relative_action[mask] = absolute_action[mask] - current_state[mask]

    Args:
        delta_indices: List of dimension indices to apply delta conversion.
                      If None, all dimensions are converted.
                      Example: [0, 1, 2, 3, 4, 5, 6] for first 7 dims only.

    Example:
        # Convert all action dimensions to relative
        step = AbsoluteToRelativeActionProcessorStep()

        # Convert only first 7 dimensions to relative (e.g., joint positions)
        # Keep remaining dimensions absolute (e.g., gripper)
        step = AbsoluteToRelativeActionProcessorStep(delta_indices=[0, 1, 2, 3, 4, 5, 6])

    """

    delta_indices: list[int] | None = None
    """List of dimension indices to apply delta conversion. None = all dimensions."""

    def __post_init__(self):
        """Convert delta_indices to list if it's a range or other iterable."""
        if self.delta_indices is not None and not isinstance(self.delta_indices, list):
            self.delta_indices = list(self.delta_indices)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """
        Convert absolute actions to relative actions.

        Args:
            transition: The environment transition containing observation and action data.

        Returns:
            A new transition with actions converted to relative values.
        """
        transition = transition.copy()

        # Get current state from observation
        obs = transition.get(TransitionKey.OBSERVATION, {})
        if obs is None:
            return transition

        current_state = obs.get(OBS_STATE)
        if current_state is None:
            return transition

        # Get absolute action
        action = transition.get(TransitionKey.ACTION)
        if action is None:
            return transition

        if not isinstance(action, torch.Tensor):
            action = torch.tensor(action)

        # Ensure tensors are on the same device
        device = action.device
        current_state = current_state.to(device)

        # Handle different tensor dimensions
        # action: (B, D) or (B, T, D) where T is time horizon
        # state: (B, D) - current state at current timestep

        if action.ndim - current_state.ndim == 1:
            # Expand state to match action's time dimension: (B, D) -> (B, T, D)
            # First add time dimension: (B, D) -> (B, 1, D)
            # Then repeat along time dimension to match action's first dim
            T = action.shape[1]  # Get time horizon from action
            current_state_expanded = current_state.unsqueeze(1).repeat(1, T, 1)
        elif action.ndim == 2 and current_state.ndim == 2:
            current_state_expanded = current_state
        else:
            # Unsupported dimension configuration
            return transition

        # Compute relative action
        relative_action = action.clone()

        if self.delta_indices is None:
            # Apply to all dimensions
            relative_action = torch.sub(action, current_state_expanded)
        else:
            # Apply only to specified dimensions using list indexing (vectorized)
            max_idx = min(action.shape[-1], current_state_expanded.shape[-1])
            valid_indices = [idx for idx in self.delta_indices if idx < max_idx]
            relative_action[..., valid_indices] = action[..., valid_indices] - current_state_expanded[..., valid_indices]

        transition[TransitionKey.ACTION] = relative_action
        return transition

    def get_config(self) -> dict[str, Any]:
        """Returns configuration for serialization to policy_preprocessor.json."""
        return {
            "delta_indices": self.delta_indices,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """
        Feature shapes remain unchanged - only values are transformed.
        """
        return features

@dataclass
@ProcessorStepRegistry.register(name="relative_to_absolute_action")
class RelativeToAbsoluteActionProcessorStep(ProcessorStep):
    """
    Converts relative actions back to absolute actions.

    This is the inverse operation of AbsoluteToRelativeActionProcessorStep.
    Used in post-processing to convert predicted relative actions back to
    absolute positions for robot execution.

    Formula: absolute_action[mask] = relative_action[mask] + current_state[mask]

    Args:
        delta_indices: List of dimension indices to apply conversion.
                      If None, all dimensions are converted.
                      Should match the delta_indices used in AbsoluteToRelativeActionProcessorStep.
    """

    delta_indices: list[int] | None = None
    """List of dimension indices to apply conversion. None = all dimensions."""

    def __post_init__(self):
        """Convert delta_indices to list if it's a range or other iterable."""
        if self.delta_indices is not None and not isinstance(self.delta_indices, list):
            self.delta_indices = list(self.delta_indices)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """
        Convert relative actions to absolute actions.
        
        Args:
            transition: The environment transition containing action data.
            
        Returns:
            A new transition with actions converted to absolute values.
        """
        transition = transition.copy()
        
        # Get relative action
        action = transition.get(TransitionKey.ACTION)
        if action is None:
            return transition
        
        if not isinstance(action, torch.Tensor):
            action = torch.tensor(action)
        
        device = action.device
        
        # Try to get current state from observation
        obs = transition.get(TransitionKey.OBSERVATION)
        if obs is None:
            # No observation available, cannot convert relative to absolute
            return transition
        current_state = obs.get(OBS_STATE)
        if current_state is None:
            return transition
        current_state = current_state.to(device)
        
        # Handle different tensor dimensions
        if action.ndim - current_state.ndim == 1:
            # Expand state to match action's time dimension: (B, D) -> (B, T, D)
            T = action.shape[1]  # Get time horizon from action
            current_state_expanded = current_state.unsqueeze(1).repeat(1, T, 1)
        elif action.ndim == 2 and current_state.ndim == 2:
            current_state_expanded = current_state
        else:
            return transition

        # Compute absolute action
        absolute_action = action.clone()

        if self.delta_indices is None:
            # Apply to all dimensions
            absolute_action = torch.add(action, current_state_expanded)
        else:
            # Apply only to specified dimensions using list indexing (vectorized)
            max_idx = min(action.shape[-1], current_state_expanded.shape[-1])
            valid_indices = [idx for idx in self.delta_indices if idx < max_idx]
            absolute_action[..., valid_indices] = action[..., valid_indices] + current_state_expanded[..., valid_indices]

        transition[TransitionKey.ACTION] = absolute_action
        return transition

    def get_config(self) -> dict[str, Any]:
        """Returns configuration for serialization to policy_postprocessor.json."""
        return {
            "delta_indices": self.delta_indices,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """Feature shapes remain unchanged."""
        return features
