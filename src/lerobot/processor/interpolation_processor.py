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
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.interpolate import interp1d

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature

from lerobot.types import EnvTransition, TransitionKey
from .pipeline import ProcessorStep, ProcessorStepRegistry


@dataclass
@ProcessorStepRegistry.register(name="action_interpolation")
class ActionInterpolationProcessorStep(ProcessorStep):
    """
    Interpolates action chunks to a specified number of output actions.

    Takes an action chunk of shape (B, T_in, D) loaded via delta_timestamps
    and interpolates it to (B, T_out, D) using linear interpolation within
    a specified time horizon.

    Uses scipy.interpolate.interp1d for interpolation:
        t = np.arange(T) / fps
        L = interp1d(t, actions, axis=0)
        q = np.linspace(0, duration_s, num_actions)
        interpolated = L(q)

    Args:
        fps: Frame rate of the input data (used to compute time axis).
        duration_s: Time duration in seconds to interpolate over.
                   Actions beyond this duration are ignored.
        num_actions: Number of output action points.
                    Output shape will be (B, num_actions, D).

    Example:
        # Input: 50 frames at 30fps (~1.67s), output: 50 actions over 1.0s
        step = ActionInterpolationProcessorStep(
            fps=30.0,
            duration_s=1.0,
            num_actions=50,
        )
    """

    fps: float = 30.0
    """Frame rate of the input data."""

    duration_s: float = 1.0
    """Time duration in seconds to interpolate over."""

    num_actions: int = 50
    """Number of output action points."""

    def get_config(self) -> dict[str, Any]:
        """Returns configuration for serialization to policy_preprocessor.json."""
        return {
            "fps": self.fps,
            "duration_s": self.duration_s,
            "num_actions": self.num_actions,
        }

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """
        Interpolate action chunk to specified number of actions.

        Args:
            transition: The environment transition containing action data.
                       Action should have shape (B, T, D) or (T, D).

        Returns:
            A new transition with interpolated actions of shape
            (B, num_actions, D) or (num_actions, D).
        """
        transition = transition.copy()

        action = transition.get(TransitionKey.ACTION)
        if action is None:
            return transition

        if isinstance(action, torch.Tensor):
            device = action.device
            dtype = action.dtype
            action_np = action.cpu().numpy()
        else:
            device = None
            dtype = torch.float32
            action_np = np.asarray(action)

        # Handle both batched and unbatched inputs
        squeeze_batch = False
        if action_np.ndim == 2:
            # (T, D) -> (1, T, D)
            action_np = action_np[np.newaxis, ...]
            squeeze_batch = True
        elif action_np.ndim != 3:
            # Unsupported shape
            return transition

        B, T_in, D = action_np.shape

        # Compute input time axis: [0, 1/fps, 2/fps, ..., (T_in-1)/fps]
        t_in = np.arange(T_in) / self.fps

        # Compute output query times: [0, ..., duration_s] with num_actions points
        # Clamp to available time range
        max_time = t_in[-1]
        end_time = min(self.duration_s, max_time)
        t_out = np.linspace(0, end_time, self.num_actions)

        # Interpolate each batch using scipy interp1d
        interpolated_list = []
        for b in range(B):
            # interp1d along time axis (axis=0)
            interp_func = interp1d(t_in, action_np[b], axis=0, kind='linear', fill_value='extrapolate')
            interpolated_list.append(interp_func(t_out))

        interpolated_np = np.stack(interpolated_list, axis=0)  # (B, num_actions, D)

        if squeeze_batch:
            interpolated_np = interpolated_np.squeeze(0)

        # Convert back to torch tensor
        interpolated = torch.from_numpy(interpolated_np).to(dtype=dtype)
        if device is not None:
            interpolated = interpolated.to(device)

        transition[TransitionKey.ACTION] = interpolated
        return transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """
        Update action feature shape to reflect interpolated output.

        The time dimension changes from T_in to num_actions.
        """
        features = {k: dict(v) for k, v in features.items()}

        action_features = features.get(PipelineFeatureType.ACTION, {})
        for key, pf in action_features.items():
            if pf.type == FeatureType.ACTION:
                # Update shape: last dim stays same, time dim becomes num_actions
                old_shape = pf.shape
                if len(old_shape) >= 1:
                    # Assume shape is (D,) for single action or (T, D) for chunk
                    # Output will be (num_actions, D)
                    new_shape = (self.num_actions, old_shape[-1])
                    action_features[key] = PolicyFeature(type=pf.type, shape=new_shape)

        features[PipelineFeatureType.ACTION] = action_features
        return features
