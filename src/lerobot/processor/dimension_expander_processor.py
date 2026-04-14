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
Processor step for expanding reduced dimensions back to original dimensions.

This is the inverse of DimensionSelectorProcessorStep. It expands tensors that were
previously reduced by dimension selection back to their original size, filling
non-selected dimensions with a specified fill value (default: -1).
"""

from dataclasses import dataclass, field
from typing import Any

import torch

from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.utils.constants import OBS_STATE

from lerobot.types import EnvTransition, TransitionKey
from .pipeline import ProcessorStep, ProcessorStepRegistry


@dataclass
@ProcessorStepRegistry.register(name="dimension_expander")
class DimensionExpanderProcessorStep(ProcessorStep):
    """
    Expands reduced dimensions back to original dimensions.

    This processor step is the inverse of DimensionSelectorProcessorStep. It takes
    tensors that were sliced to a subset of dimensions and expands them back to
    the original size, filling non-selected dimensions with a fill value.

    Args:
        original_dim: The original dimension size to expand to.
        start_dim: Starting dimension index where the reduced data should be placed.
        end_dim: Ending dimension index (exclusive) where the reduced data ends.
        fill_value: Value to fill non-selected dimensions with. Default is -1.
        targets: Dictionary mapping keys to specific config (original_dim, start_dim, end_dim, fill_value).

    Examples:
        # Expand action from 7 dims back to 14 dims, placing at positions 7-13 (default)
        # This matches DimensionSelectorProcessorStep with start_dim=7, end_dim=None
        step = DimensionExpanderProcessorStep(
            original_dim=14,
            start_dim=7,
            end_dim=None,
            fill_value=-1,
            targets=["action"]
        )

        # Different configs for different targets
        step = DimensionExpanderProcessorStep(
            targets={
                "action": {"original_dim": 14, "start_dim": 7, "end_dim": None, "fill_value": -1},
            }
        )
    """

    original_dim: int = 14
    start_dim: int = 7  # Default matches DimensionSelectorProcessorStep for action
    end_dim: int | None = None
    fill_value: float = -1.0
    targets: dict[str, dict[str, Any] | None] | list[str] | None = None

    def __post_init__(self):
        if self.targets is None:
            self.targets = ["action"]

        # Normalize targets to dict format
        if isinstance(self.targets, list):
            self.targets = {k: {} for k in self.targets}

        # Ensure values are dicts
        self.targets = {k: (v if v is not None else {}) for k, v in self.targets.items()}

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """
        Expands the specified tensors in the transition back to original dimensions.

        Args:
            transition: The environment transition dictionary.

        Returns:
            Modified transition with expanded tensors.
        """
        for target, config in self.targets.items():
            original_dim = config.get("original_dim", self.original_dim)
            start = config.get("start_dim", self.start_dim)
            end = config.get("end_dim", self.end_dim)
            fill = config.get("fill_value", self.fill_value)
            self._expand_target(transition, target, original_dim, start, end, fill)
        return transition

    def _expand_target(
        self,
        data: Any,
        target: str,
        original_dim: int,
        start_dim: int,
        end_dim: int | None,
        fill_value: float,
    ):
        parts = target.split(".")
        current = data

        # Navigate to the parent of the leaf key
        for part in parts[:-1]:
            if isinstance(current, dict):
                if part in current:
                    current = current[part]
                elif hasattr(TransitionKey, part.upper()) and TransitionKey(part) in current:
                    current = current[TransitionKey(part)]
                else:
                    return
            else:
                return

        leaf_key = parts[-1]
        if isinstance(current, dict):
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

            if actual_key is None and len(parts) > 1:
                if target in current:
                    actual_key = target

            if actual_key is None:
                return

            tensor = current[actual_key]

            if not isinstance(tensor, torch.Tensor):
                try:
                    tensor = torch.as_tensor(tensor)
                except Exception:
                    return

            if tensor.ndim == 0:
                return

            # Calculate the end dimension
            if end_dim is None:
                actual_end = start_dim + tensor.shape[-1]
            else:
                actual_end = end_dim

            # Create expanded tensor filled with fill_value
            expanded_shape = list(tensor.shape)
            expanded_shape[-1] = original_dim
            expanded = torch.full(expanded_shape, fill_value, dtype=tensor.dtype, device=tensor.device)

            # Place the reduced tensor in the correct position
            expanded[..., start_dim:actual_end] = tensor

            current[actual_key] = expanded

    def get_config(self) -> dict[str, Any]:
        """Returns configuration for serialization."""
        return {
            "original_dim": self.original_dim,
            "start_dim": self.start_dim,
            "end_dim": self.end_dim,
            "fill_value": self.fill_value,
            "targets": self.targets,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """
        Updates feature shapes to reflect the dimension expansion.
        """
        new_features = dict(features)

        for target, config in self.targets.items():
            original_dim = config.get("original_dim", self.original_dim)

            parts = target.split(".")

            if parts[0] == "action":
                ft_type = PipelineFeatureType.ACTION
                feature_key = "action"
            elif parts[0] == "observation":
                ft_type = PipelineFeatureType.OBSERVATION
                feature_key = ".".join(parts[1:])
            else:
                continue

            if ft_type in new_features and feature_key in new_features[ft_type]:
                feature = new_features[ft_type][feature_key]
                if len(feature.shape) > 0:
                    new_shape = feature.shape[:-1] + (original_dim,)
                    new_features[ft_type][feature_key] = PolicyFeature(
                        type=feature.type, shape=new_shape
                    )

        return new_features
