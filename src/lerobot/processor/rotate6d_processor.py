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
Processor steps for converting rotations to 6D rotation representation.

This module provides processor steps that convert quaternion and Euler angles to 6D rotation
representation, which is continuous and singularity-free. The 6D representation is useful for
learning-based approaches as it avoids discontinuities present in other rotation representations.

Reference: Zhou et al., "On the Continuity of Rotation Representations in Neural Networks"
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.utils.constants import OBS_STATE

from lerobot.types import PolicyAction
from .pipeline import ActionProcessorStep, ObservationProcessorStep, ProcessorStepRegistry


def quat_to_rotate6d(q: np.ndarray, scalar_first: bool = False) -> np.ndarray:
    """
    Convert quaternion to 6D rotation representation.
    
    Args:
        q: Quaternion array of shape (..., 4)
        scalar_first: If True, quaternion format is (w,x,y,z), else (x,y,z,w)
        
    Returns:
        6D rotation representation of shape (..., 6)
    """
    return R.from_quat(q, scalar_first=scalar_first).as_matrix()[..., :, :2].reshape(q.shape[:-1] + (6,))


def euler_to_rotate6d(euler: np.ndarray, pattern: str = "xyz") -> np.ndarray:
    """
    Convert Euler angles to 6D rotation representation.
    
    Args:
        euler: Euler angles array of shape (..., 3)
        pattern: Euler angle sequence (e.g., "xyz", "zyx")
        
    Returns:
        6D rotation representation of shape (..., 6)
    """
    return R.from_euler(pattern, euler, degrees=False).as_matrix()[..., :, :2].reshape(euler.shape[:-1] + (6,))


@dataclass
@ProcessorStepRegistry.register(name="quat_to_rotate6d")
class QuatToRotate6DProcessorStep(ObservationProcessorStep):
    """
    Converts quaternion rotations to 6D rotation representation in observations.
    
    This processor step extracts quaternion components from observation tensors, converts them
    to 6D rotation representation, and replaces them in place. The 6D representation uses the
    first two columns of the rotation matrix, providing a continuous representation without
    singularities.
    
    Dimension change: quaternion (4D) -> 6D rotation (6D) = +2 dimensions
    
    Args:
        quat_indices: Tuple of (start, end) indices or (i1, i2, i3, i4) for quaternion components.
                     If None, assumes entire observation is quaternion.
        scalar_first: If True, quaternion format is (w,x,y,z), else (x,y,z,w). Default is False (PyTorch convention).
        
    Examples:
        # Convert state with quaternion: [x,y,z, qx,qy,qz,qw, grip] (8D) -> [x,y,z, r6d×6, grip] (10D)
        QuatToRotate6DProcessorStep(quat_indices=(3,4,5,6), scalar_first=False)
        
        # Convert full quaternion observation
        QuatToRotate6DProcessorStep(quat_indices=None, scalar_first=False)
    """
    
    quat_indices: tuple[int, ...] | None = None
    scalar_first: bool = False
    
    def observation(self, observation: dict[str, Any]) -> dict[str, Any]:
        """
        Convert quaternion to 6D rotation in observation state.
        
        Args:
            observation: Dictionary containing observation data
            
        Returns:
            Modified observation dictionary with 6D rotation replacing quaternion
        """
        new_observation = dict(observation)
        
        # Process observation.state
        if OBS_STATE in new_observation:
            obs_tensor = new_observation[OBS_STATE]
            
            # Convert to numpy for processing
            if isinstance(obs_tensor, torch.Tensor):
                was_torch = True
                device = obs_tensor.device
                dtype = obs_tensor.dtype
                obs_np = obs_tensor.cpu().numpy()
            else:
                was_torch = False
                obs_np = np.asarray(obs_tensor)
            
            # Extract quaternion
            if self.quat_indices is None:
                # Entire observation is quaternion
                quat = obs_np
                prefix = np.array([])
                suffix = np.array([])
            elif len(self.quat_indices) == 4:
                # Individual indices
                quat = obs_np[..., list(self.quat_indices)]
                # Collect prefix and suffix
                all_indices = set(range(obs_np.shape[-1]))
                quat_set = set(self.quat_indices)
                other_indices = sorted(all_indices - quat_set)
                
                # Split into prefix and suffix
                prefix_indices = [i for i in other_indices if i < min(self.quat_indices)]
                suffix_indices = [i for i in other_indices if i > max(self.quat_indices)]
                
                prefix = obs_np[..., prefix_indices] if prefix_indices else np.array([])
                suffix = obs_np[..., suffix_indices] if suffix_indices else np.array([])
            else:
                raise ValueError(f"quat_indices must be None or tuple of 4 indices, got {self.quat_indices}")
            
            # Convert to 6D rotation
            rotate6d = quat_to_rotate6d(quat, scalar_first=self.scalar_first)
            
            # Concatenate back
            parts = []
            if prefix.size > 0:
                parts.append(prefix)
            parts.append(rotate6d)
            if suffix.size > 0:
                parts.append(suffix)
            
            result = np.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]
            
            # Convert back to original type
            if was_torch:
                result = torch.from_numpy(result).to(device=device, dtype=dtype)
            
            new_observation[OBS_STATE] = result
        
        return new_observation
    
    def get_config(self) -> dict[str, Any]:
        """Returns configuration for serialization."""
        return {
            "quat_indices": self.quat_indices,
            "scalar_first": self.scalar_first,
        }
    
    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """
        Updates feature shapes to reflect quaternion -> 6D rotation conversion.
        
        The shape changes from (..., N) to (..., N+2) since quaternion (4D) becomes 6D rotation (6D).
        """
        new_features = dict(features)
        
        if PipelineFeatureType.OBSERVATION in new_features:
            if OBS_STATE in new_features[PipelineFeatureType.OBSERVATION]:
                feature = new_features[PipelineFeatureType.OBSERVATION][OBS_STATE]
                
                if len(feature.shape) > 0:
                    # Quaternion (4) -> 6D rotation (6) = +2 dimensions
                    original_dim = feature.shape[-1]
                    new_dim = original_dim + 2
                    
                    # Update shape
                    new_shape = feature.shape[:-1] + (new_dim,)
                    new_features[PipelineFeatureType.OBSERVATION][OBS_STATE] = PolicyFeature(
                        type=feature.type,
                        shape=new_shape
                    )
        
        return new_features


@dataclass
@ProcessorStepRegistry.register(name="euler_to_rotate6d")
class EulerToRotate6DProcessorStep(ActionProcessorStep):
    """
    Converts Euler angle rotations to 6D rotation representation in actions.
    
    This processor step extracts Euler angle components from action tensors, converts them
    to 6D rotation representation, and replaces them in place. The 6D representation uses the
    first two columns of the rotation matrix, providing a continuous representation without
    singularities.
    
    Dimension change: Euler angles (3D) -> 6D rotation (6D) = +3 dimensions
    
    Args:
        euler_indices: Tuple of (start, end) indices or (i1, i2, i3) for Euler angle components.
                      If None, assumes entire action is Euler angles.
        pattern: Euler angle sequence (e.g., "xyz", "zyx"). Default is "xyz".
        
    Examples:
        # Convert action with Euler angles: [x,y,z, rx,ry,rz, grip] (7D) -> [x,y,z, r6d×6, grip] (10D)
        EulerToRotate6DProcessorStep(euler_indices=(3,4,5), pattern="xyz")
        
        # Convert full Euler angle action
        EulerToRotate6DProcessorStep(euler_indices=None, pattern="xyz")
    """
    
    euler_indices: tuple[int, ...] | None = None
    pattern: str = "xyz"
    
    def action(self, action: PolicyAction) -> PolicyAction:
        """
        Convert Euler angles to 6D rotation in action.
        
        Args:
            action: Input action tensor
            
        Returns:
            Modified action with 6D rotation replacing Euler angles
        """
        if not isinstance(action, torch.Tensor):
            raise ValueError(f"EulerToRotate6DProcessorStep expects a tensor action, got {type(action)}")
        
        # Convert to numpy for processing
        device = action.device
        dtype = action.dtype
        action_np = action.cpu().numpy()
        
        # Extract Euler angles
        if self.euler_indices is None:
            # Entire action is Euler angles
            euler = action_np
            prefix = np.array([])
            suffix = np.array([])
        elif len(self.euler_indices) == 3:
            # Individual indices
            euler = action_np[..., list(self.euler_indices)]
            # Collect prefix and suffix
            all_indices = set(range(action_np.shape[-1]))
            euler_set = set(self.euler_indices)
            other_indices = sorted(all_indices - euler_set)
            
            # Split into prefix and suffix
            prefix_indices = [i for i in other_indices if i < min(self.euler_indices)]
            suffix_indices = [i for i in other_indices if i > max(self.euler_indices)]
            
            prefix = action_np[..., prefix_indices] if prefix_indices else np.array([])
            suffix = action_np[..., suffix_indices] if suffix_indices else np.array([])
        else:
            raise ValueError(f"euler_indices must be None or tuple of 3 indices, got {self.euler_indices}")
        
        # Convert to 6D rotation
        rotate6d = euler_to_rotate6d(euler, pattern=self.pattern)
        
        # Concatenate back
        parts = []
        if prefix.size > 0:
            parts.append(prefix)
        parts.append(rotate6d)
        if suffix.size > 0:
            parts.append(suffix)
        
        result = np.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0]
        
        # Convert back to tensor
        result = torch.from_numpy(result).to(device=device, dtype=dtype)
        
        return result
    
    def get_config(self) -> dict[str, Any]:
        """Returns configuration for serialization."""
        return {
            "euler_indices": self.euler_indices,
            "pattern": self.pattern,
        }
    
    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """
        Updates feature shapes to reflect Euler angles -> 6D rotation conversion.
        
        The shape changes from (..., N) to (..., N+3) since Euler angles (3D) become 6D rotation (6D).
        """
        new_features = dict(features)
        
        if PipelineFeatureType.ACTION in new_features:
            for key, feature in new_features[PipelineFeatureType.ACTION].items():
                if len(feature.shape) > 0:
                    # Euler angles (3) -> 6D rotation (6) = +3 dimensions
                    original_dim = feature.shape[-1]
                    new_dim = original_dim + 3
                    
                    # Update shape
                    new_shape = feature.shape[:-1] + (new_dim,)
                    new_features[PipelineFeatureType.ACTION][key] = PolicyFeature(
                        type=feature.type,
                        shape=new_shape
                    )
        
        return new_features
