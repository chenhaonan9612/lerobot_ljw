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

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.types import EnvTransition, TransitionKey
from lerobot.utils.constants import OBS_STATE

from .delta_action_processor import MapDeltaActionToRobotActionStep, MapTensorToDeltaActionDictStep
from .pipeline import ProcessorStep, ProcessorStepRegistry

# Re-export for backward compatibility
__all__ = [
    "MapDeltaActionToRobotActionStep",
    "MapTensorToDeltaActionDictStep",
    "RelativeActionsProcessorStep",
    "AbsoluteActionsProcessorStep",
    "to_relative_actions",
    "to_absolute_actions",
    "AbsoluteToRelativeActionProcessorStep", #后面这两个是自己写的
    "RelativeToAbsoluteActionProcessorStep"
]


def to_relative_actions(actions: Tensor, state: Tensor, mask: Sequence[bool]) -> Tensor:
    """Convert absolute actions to relative: relative = action - state (for masked dims).

    Args:
        actions: (B, T, action_dim) or (B, action_dim).
        state: (B, state_dim). Broadcast across time dimension.
        mask: Which dims to convert. Can be shorter than action_dim.
    """
    mask_t = torch.tensor(mask, dtype=actions.dtype, device=actions.device)
    dims = mask_t.shape[0]
    # Align state to the same device/dtype as actions. _last_state is cached before
    # DeviceProcessorStep moves the transition, so it can be on CPU while actions are on CUDA.
    if state.device != actions.device or state.dtype != actions.dtype:
        state = state.to(device=actions.device, dtype=actions.dtype)
    state_offset = state[..., :dims] * mask_t
    if actions.ndim == 3:
        state_offset = state_offset.unsqueeze(-2)
    actions = actions.clone()
    actions[..., :dims] -= state_offset
    return actions


def to_absolute_actions(actions: Tensor, state: Tensor, mask: Sequence[bool]) -> Tensor:
    """Convert relative actions back to absolute: absolute = relative + state (for masked dims).

    Args:
        actions: (B, T, action_dim) or (B, action_dim).
        state: (B, state_dim). Broadcast across time dimension.
        mask: Which dims to convert. Can be shorter than action_dim.
    """
    mask_t = torch.tensor(mask, dtype=actions.dtype, device=actions.device)
    dims = mask_t.shape[0]
    # Align state to the same device/dtype as actions. _last_state is cached before
    # DeviceProcessorStep moves the transition, so it can be on CPU while actions are on CUDA.
    if state.device != actions.device or state.dtype != actions.dtype:
        state = state.to(device=actions.device, dtype=actions.dtype)
    state_offset = state[..., :dims] * mask_t
    if actions.ndim == 3:
        state_offset = state_offset.unsqueeze(-2)
    actions = actions.clone()
    actions[..., :dims] += state_offset
    return actions


@ProcessorStepRegistry.register("delta_actions_processor")
@dataclass
class RelativeActionsProcessorStep(ProcessorStep):
    """Converts absolute actions to relative actions (action -= state) for masked dimensions.

    Mirrors OpenPI's DeltaActions transform. Applied during preprocessing so the model
    trains on relative offsets instead of absolute positions.
    Caches the last seen state so a paired AbsoluteActionsProcessorStep can reverse
    the conversion during postprocessing.

    Attributes:
        enabled: Whether to apply the relative conversion.
        exclude_joints: Joint names to keep absolute (not converted to relative).
        action_names: Action dimension names from dataset metadata, used to build
            the mask from exclude_joints. If None, all dims are converted.
    """

    enabled: bool = False
    exclude_joints: list[str] = field(default_factory=list)
    action_names: list[str] | None = None
    _last_state: torch.Tensor | None = field(default=None, init=False, repr=False)

    def _build_mask(self, action_dim: int) -> list[bool]:
        if not self.exclude_joints or self.action_names is None:
            return [True] * action_dim

        exclude_tokens = [str(name).lower() for name in self.exclude_joints if name]
        if not exclude_tokens:
            return [True] * action_dim

        mask = []
        for name in self.action_names[:action_dim]:
            action_name = str(name).lower()
            is_excluded = any(token == action_name or token in action_name for token in exclude_tokens)
            mask.append(not is_excluded)

        if len(mask) < action_dim:
            mask.extend([True] * (action_dim - len(mask)))

        return mask

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        observation = transition.get(TransitionKey.OBSERVATION, {})
        state = observation.get(OBS_STATE) if observation else None

        # Always cache state for the paired AbsoluteActionsProcessorStep
        if state is not None:
            self._last_state = state

        if not self.enabled:
            return transition

        new_transition = transition.copy()
        action = new_transition.get(TransitionKey.ACTION)
        if action is None or state is None:
            return new_transition

        mask = self._build_mask(action.shape[-1])
        new_transition[TransitionKey.ACTION] = to_relative_actions(action, state, mask)
        return new_transition

    def get_config(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "exclude_joints": self.exclude_joints,
            "action_names": self.action_names,
        }

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


@ProcessorStepRegistry.register("absolute_actions_processor")
@dataclass
class AbsoluteActionsProcessorStep(ProcessorStep):
    """Converts relative actions back to absolute actions (action += state) for all dimensions.

    Mirrors OpenPI's AbsoluteActions transform. Applied during postprocessing so
    predicted relative offsets are converted back to absolute positions for execution.
    Reads the cached state from its paired RelativeActionsProcessorStep.

    Attributes:
        enabled: Whether to apply the absolute conversion.
        relative_step: Reference to the paired RelativeActionsProcessorStep that caches state.
    """

    enabled: bool = False
    relative_step: RelativeActionsProcessorStep | None = field(default=None, repr=False)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        if not self.enabled:
            return transition

        if self.relative_step is None:
            raise RuntimeError(
                "AbsoluteActionsProcessorStep requires a paired RelativeActionsProcessorStep "
                "but relative_step is None. Ensure relative_step is set when constructing the postprocessor."
            )

        if self.relative_step._last_state is None:
            raise RuntimeError(
                "AbsoluteActionsProcessorStep requires state from RelativeActionsProcessorStep "
                "but no state has been cached. Ensure the preprocessor runs before the postprocessor."
            )

        new_transition = transition.copy()
        action = new_transition.get(TransitionKey.ACTION)
        if action is None:
            return new_transition

        mask = self.relative_step._build_mask(action.shape[-1])
        new_transition[TransitionKey.ACTION] = to_absolute_actions(
            action, self.relative_step._last_state, mask
        )
        return new_transition

    def get_config(self) -> dict[str, Any]:
        return {"enabled": self.enabled}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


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