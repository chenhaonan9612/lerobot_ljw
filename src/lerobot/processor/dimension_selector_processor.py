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
Processor steps for selecting specific dimensions from actions and observations.

This module provides processor steps that allow you to slice tensors to specific dimensions,
which is useful when you want to:
- Train a model on a subset of action dimensions (e.g., first 7 of 14 dimensions)
- Use only certain observation dimensions
- Filter out irrelevant data before feeding to the model
"""

from dataclasses import dataclass
from typing import Any

import torch

from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.utils.constants import OBS_STATE

from .core import EnvTransition, PolicyAction, TransitionKey
from .pipeline import ProcessorStep, ProcessorStepRegistry


@dataclass
@ProcessorStepRegistry.register(name="dimension_selector")
class DimensionSelectorProcessorStep(ProcessorStep):
    """
    Selects specific dimensions from tensors in the transition.

    This processor step slices tensors to keep only the specified dimensions.
    It can apply to multiple keys in the transition, handling nested keys like "observation.state".
    It supports different dimensions for different targets.

    Args:
        start_dim: Default starting dimension index (inclusive) if not specified in target config.
        end_dim: Default ending dimension index (exclusive) if not specified in target config.
        targets: List of keys or Dictionary mapping keys to specific config (start_dim, end_dim).
                 Defaults to ["action", "observation.state"] using default start/end dims.

    Examples:
        # Select first 7 dimensions from action and observation.state (using defaults)
        step = DimensionSelectorProcessorStep(start_dim=0, end_dim=7)

        # Different dimensions for action and observation
        step = DimensionSelectorProcessorStep(
            targets={
                "action": {"start_dim": 0, "end_dim": 6},
                "observation.state": {"start_dim": 0, "end_dim": 14}
            }
        )
    """

    start_dim: int = 0
    end_dim: int | None = None
    targets: dict[str, dict[str, int] | None] | list[str] | None = None

    def __post_init__(self):
        if self.targets is None:
            self.targets = ["action", OBS_STATE]
        
        # Normalize targets to dict format
        if isinstance(self.targets, list):
            self.targets = {k: {} for k in self.targets}
        
        # Ensure values are dicts (handle None if user passed {"key": None})
        self.targets = {k: (v if v is not None else {}) for k, v in self.targets.items()}


    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """
        Slices the specified tensors in the transition to the dimension range.

        Args:
            transition: The environment transition dictionary.

        Returns:
            Modified transition with sliced tensors.
        """
        for target, config in self.targets.items():
            start = config.get("start_dim", self.start_dim)
            end = config.get("end_dim", self.end_dim)
            self._slice_target(transition, target, start, end)
        return transition

    def _slice_target(self, data: Any, target: str, start_dim: int, end_dim: int | None):
        parts = target.split(".")
        current = data

        # Navigate to the parent of the leaf key
        for part in parts[:-1]:
            if isinstance(current, dict):
                # Try both string key and TransitionKey enum
                if part in current:
                    current = current[part]
                elif hasattr(TransitionKey, part.upper()) and TransitionKey(part) in current:
                    current = current[TransitionKey(part)]
                else:
                    # Key path not found, skip
                    return
            else:
                return

        leaf_key = parts[-1]
        if isinstance(current, dict):
            # Try both string key and direct key
            actual_key = None
            if leaf_key in current:
                actual_key = leaf_key
            elif hasattr(TransitionKey, leaf_key.upper()):
                try:
                    enum_key = TransitionKey(leaf_key)
                    if enum_key in current:
                        actual_key = enum_key
                except ValueError:
                    pass

            # Special handling for observation keys:
            # If leaf_key is "state" and not found, try the full target as the key
            # This handles cases where observation dict uses "observation.state" as key
            if actual_key is None and len(parts) > 1:
                # Check if the full target (e.g., "observation.state") exists as a key
                if target in current:
                    actual_key = target

            if actual_key is None:
                return

            tensor1 = current[actual_key]

            # Ensure tensor
            if not isinstance(tensor1, torch.Tensor):
                try:
                    tensor1 = torch.as_tensor(tensor1)
                except Exception:
                    # If conversion fails, skip
                    return

            # Check dimensions
            if tensor1.ndim == 0:
                 return

            # Slice
            if end_dim is None:
                sliced = tensor1[..., start_dim:]
            else:
                sliced = tensor1[..., start_dim : end_dim]

            current[actual_key] = sliced

    def get_config(self) -> dict[str, Any]:
        """Returns configuration for serialization."""
        return {
            "start_dim": self.start_dim,
            "end_dim": self.end_dim,
            "targets": self.targets,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """
        Updates feature shapes to reflect the dimension selection.
        """
        new_features = dict(features)

        for target, config in self.targets.items():
            start = config.get("start_dim", self.start_dim)
            end = config.get("end_dim", self.end_dim)
            
            parts = target.split(".")
            
            # Determine FeatureType and feature name
            if parts[0] == "action":
                ft_type = PipelineFeatureType.ACTION
                ft_name = "action" # Usually action is just "action" in features dict key?
                # Actually pipeline features are structure: {ACTION: {"action": ...}, OBSERVATION: {"state": ...}}
                pass
            elif parts[0] == "observation":
                ft_type = PipelineFeatureType.OBSERVATION
                # ft_name is the rest
                ft_name = ".".join(parts[1:])
            else:
                continue

            if ft_type in new_features:
                # Determine the feature key to look up
                # For ACTION: key is "action"
                # For OBSERVATION: key could be "state" or "observation.state" depending on how features are stored
                feature_key = ft_name

                # Try the short name first (e.g., "state"), then the full name (e.g., "observation.state")
                if feature_key not in new_features[ft_type]:
                    # Try full target name for observation features
                    if ft_type == PipelineFeatureType.OBSERVATION:
                        feature_key = target  # e.g., "observation.state"

                if feature_key in new_features[ft_type]:
                    feature = new_features[ft_type][feature_key]
                    if len(feature.shape) > 0:
                        original_dim = feature.shape[-1]
                        
                        target_end = end if end is not None else original_dim
                        new_dim = target_end - start
                        new_shape = feature.shape[:-1] + (new_dim,)
                        new_features[ft_type][feature_key] = PolicyFeature(
                            type=feature.type, shape=new_shape
                        )
        return new_features


