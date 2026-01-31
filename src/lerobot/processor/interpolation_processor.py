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
Interpolation Processor

This module provides processor steps for interpolating action chunks.
It takes an action chunk loaded via delta_timestamps and resamples it
to a specified number of actions within a given time horizon.

This is useful for:
- Generating smooth action trajectories
- Matching the action horizon expected by the policy
- Filtering out static frames during interpolation
"""

from dataclasses import dataclass
from typing import Any

import torch

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature

from .core import EnvTransition, TransitionKey
from .pipeline import ProcessorStep, ProcessorStepRegistry


@dataclass
@ProcessorStepRegistry.register(name="action_interpolation")
class ActionInterpolationProcessorStep(ProcessorStep):
    """
    Interpolates action chunks to a specified number of output actions.

    Takes an action chunk of shape (B, T_in, D) loaded via delta_timestamps
    and interpolates it to (B, T_out, D) using linear interpolation within
    a specified time horizon.

    Similar to the interpolation logic in OpenPI/PiperLeRobotHandler:
        t = np.arange(T) / fps
        L = interp1d(t, actions, axis=0)
        q = np.linspace(0, action_horizon, num_actions)
        interpolated = L(q)

    Args:
        fps: Frame rate of the input data (used to compute time axis).
        action_horizon: Time duration in seconds to interpolate over.
                       Actions beyond this horizon are ignored.
        num_actions: Number of output action points (excluding the initial state).
                    Output shape will be (B, num_actions + 1, D).
        skip_static_threshold: If > 0, skip samples where the first action delta
                              is below this threshold. Set to 0 to disable.

    Example:
        # Input: 50 frames at 30fps (~1.67s), output: 51 actions over 1.0s
        step = ActionInterpolationProcessorStep(
            fps=30.0,
            action_horizon=1.0,
            num_actions=50,
        )

        # With static frame filtering
        step = ActionInterpolationProcessorStep(
            fps=30.0,
            action_horizon=1.0,
            num_actions=50,
            skip_static_threshold=1e-5,
        )
    """

    fps: float = 30.0
    """Frame rate of the input data."""

    action_horizon: float = 1.0
    """Time duration in seconds to interpolate over."""

    num_actions: int = 50
    """Number of output action points (output will have num_actions + 1 points)."""

    skip_static_threshold: float = 0.0
    """Threshold for skipping static samples. 0 = disabled."""

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """
        Interpolate action chunk to specified number of actions.

        Args:
            transition: The environment transition containing action data.
                       Action should have shape (B, T, D) or (T, D).

        Returns:
            A new transition with interpolated actions of shape
            (B, num_actions + 1, D) or (num_actions + 1, D).
        """
        transition = transition.copy()

        action = transition.get(TransitionKey.ACTION)
        if action is None:
            return transition

        if not isinstance(action, torch.Tensor):
            action = torch.tensor(action)

        # Handle both batched and unbatched inputs
        squeeze_batch = False
        if action.ndim == 2:
            # (T, D) -> (1, T, D)
            action = action.unsqueeze(0)
            squeeze_batch = True
        elif action.ndim != 3:
            # Unsupported shape
            return transition

        B, T_in, D = action.shape
        device = action.device
        dtype = action.dtype

        # Compute input time axis: [0, 1/fps, 2/fps, ..., (T_in-1)/fps]
        t_in = torch.arange(T_in, device=device, dtype=dtype) / self.fps

        # Compute output query times: [0, ..., action_horizon] with num_actions+1 points
        # Clamp to available time range
        max_time = t_in[-1].item()
        end_time = min(self.action_horizon, max_time)
        t_out = torch.linspace(0, end_time, self.num_actions + 1, device=device, dtype=dtype)

        # Linear interpolation
        interpolated = self._linear_interpolate(action, t_in, t_out)

        # Check for static samples if threshold is set
        if self.skip_static_threshold > 0:
            # Check if first action delta is below threshold
            # This marks the sample for potential filtering by downstream code
            delta = (interpolated[:, 1] - interpolated[:, 0]).abs().max(dim=-1).values
            is_static = delta < self.skip_static_threshold
            transition["is_static_sample"] = is_static.squeeze(0) if squeeze_batch else is_static

        if squeeze_batch:
            interpolated = interpolated.squeeze(0)

        transition[TransitionKey.ACTION] = interpolated
        return transition

    def _linear_interpolate(
        self,
        values: torch.Tensor,
        t_in: torch.Tensor,
        t_out: torch.Tensor,
    ) -> torch.Tensor:
        """
        Perform linear interpolation.

        Args:
            values: Input values of shape (B, T_in, D)
            t_in: Input time points of shape (T_in,)
            t_out: Output query times of shape (T_out,)

        Returns:
            Interpolated values of shape (B, T_out, D)
        """
        B, T_in, D = values.shape
        T_out = t_out.shape[0]

        # Find indices for interpolation
        # For each t_out, find the largest t_in that is <= t_out
        # Using searchsorted: returns index where t_out would be inserted
        indices = torch.searchsorted(t_in, t_out, right=True) - 1
        indices = indices.clamp(0, T_in - 2)  # Ensure valid range for interpolation

        # Get left and right indices
        idx_left = indices
        idx_right = (indices + 1).clamp(max=T_in - 1)

        # Get corresponding time values
        t_left = t_in[idx_left]  # (T_out,)
        t_right = t_in[idx_right]  # (T_out,)

        # Compute interpolation weights
        # Handle edge case where t_left == t_right
        dt = t_right - t_left
        dt = torch.where(dt == 0, torch.ones_like(dt), dt)
        weights = (t_out - t_left) / dt  # (T_out,)
        weights = weights.clamp(0, 1)

        # Gather values at left and right indices
        # values: (B, T_in, D), indices: (T_out,)
        idx_left_expanded = idx_left.unsqueeze(0).unsqueeze(-1).expand(B, -1, D)
        idx_right_expanded = idx_right.unsqueeze(0).unsqueeze(-1).expand(B, -1, D)

        v_left = torch.gather(values, 1, idx_left_expanded)  # (B, T_out, D)
        v_right = torch.gather(values, 1, idx_right_expanded)  # (B, T_out, D)

        # Linear interpolation: v = v_left + weights * (v_right - v_left)
        weights = weights.unsqueeze(0).unsqueeze(-1)  # (1, T_out, 1)
        interpolated = v_left + weights * (v_right - v_left)

        return interpolated

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """
        Update action feature shape to reflect interpolated output.

        The time dimension changes from T_in to num_actions + 1.
        """
        features = {k: dict(v) for k, v in features.items()}

        action_features = features.get(PipelineFeatureType.ACTION, {})
        for key, pf in action_features.items():
            if pf.type == FeatureType.ACTION:
                # Update shape: last dim stays same, time dim becomes num_actions + 1
                old_shape = pf.shape
                if len(old_shape) >= 1:
                    # Assume shape is (D,) for single action or (T, D) for chunk
                    # Output will be (num_actions + 1, D)
                    new_shape = (self.num_actions + 1, old_shape[-1])
                    action_features[key] = PolicyFeature(type=pf.type, shape=new_shape)

        features[PipelineFeatureType.ACTION] = action_features
        return features
