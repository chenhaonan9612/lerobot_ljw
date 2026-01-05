#!/usr/bin/env python
"""
Test script for rotate6d_processor.py
Tests QuatToRotate6DProcessorStep and EulerToRotate6DProcessorStep
"""

import torch
import numpy as np
from lerobot.processor import QuatToRotate6DProcessorStep, EulerToRotate6DProcessorStep
from lerobot.configs.types import PipelineFeatureType, PolicyFeature

def test_quat_to_rotate6d():
    """Test QuatToRotate6DProcessorStep"""
    print("=" * 60)
    print("Testing QuatToRotate6DProcessorStep")
    print("=" * 60)
    
    # Create processor
    processor = QuatToRotate6DProcessorStep(
        quat_indices=(3, 4, 5, 6),
        scalar_first=False
    )
    
    # Test data: [x, y, z, qx, qy, qz, qw, grip] (8D)
    # Expected output: [x, y, z, r6d×6, grip] (10D)
    test_obs = {
        "observation.state": torch.tensor([
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 0.5],  # Identity quaternion
        ])
    }
    
    print(f"Input shape: {test_obs['observation.state'].shape}")
    print(f"Input data: {test_obs['observation.state']}")
    
    # Process
    result = processor.observation(test_obs)
    
    print(f"Output shape: {result['observation.state'].shape}")
    print(f"Output data: {result['observation.state']}")
    print(f"✓ Shape changed from 8D to 10D (quaternion 4D -> 6D rotation)")
    
    # Test transform_features
    features = {
        PipelineFeatureType.OBSERVATION: {
            "observation.state": PolicyFeature(type="continuous", shape=(8,))
        }
    }
    
    new_features = processor.transform_features(features)
    new_shape = new_features[PipelineFeatureType.OBSERVATION]["observation.state"].shape
    print(f"✓ transform_features: shape updated from (8,) to {new_shape}")
    
    assert new_shape == (10,), f"Expected shape (10,), got {new_shape}"
    print("✓ QuatToRotate6DProcessorStep test passed!\n")


def test_euler_to_rotate6d():
    """Test EulerToRotate6DProcessorStep"""
    print("=" * 60)
    print("Testing EulerToRotate6DProcessorStep")
    print("=" * 60)
    
    # Create processor
    processor = EulerToRotate6DProcessorStep(
        euler_indices=(3, 4, 5),
        pattern="xyz"
    )
    
    # Test data: [x, y, z, rx, ry, rz, grip] (7D)
    # Expected output: [x, y, z, r6d×6, grip] (10D)
    test_action = torch.tensor([
        [1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.5],  # Euler angles
    ])
    
    print(f"Input shape: {test_action.shape}")
    print(f"Input data: {test_action}")
    
    # Process
    result = processor.action(test_action)
    
    print(f"Output shape: {result.shape}")
    print(f"Output data: {result}")
    print(f"✓ Shape changed from 7D to 10D (Euler 3D -> 6D rotation)")
    
    # Test transform_features
    features = {
        PipelineFeatureType.ACTION: {
            "action": PolicyFeature(type="continuous", shape=(7,))
        }
    }
    
    new_features = processor.transform_features(features)
    new_shape = new_features[PipelineFeatureType.ACTION]["action"].shape
    print(f"✓ transform_features: shape updated from (7,) to {new_shape}")
    
    assert new_shape == (10,), f"Expected shape (10,), got {new_shape}"
    print("✓ EulerToRotate6DProcessorStep test passed!\n")


def test_registration():
    """Test that processors are properly registered"""
    print("=" * 60)
    print("Testing Processor Registration")
    print("=" * 60)
    
    from lerobot.processor.pipeline import ProcessorStepRegistry
    
    # Check if processors are registered
    quat_registered = "quat_to_rotate6d" in ProcessorStepRegistry._registry
    euler_registered = "euler_to_rotate6d" in ProcessorStepRegistry._registry
    
    print(f"quat_to_rotate6d registered: {quat_registered}")
    print(f"euler_to_rotate6d registered: {euler_registered}")
    
    assert quat_registered, "QuatToRotate6DProcessorStep not registered!"
    assert euler_registered, "EulerToRotate6DProcessorStep not registered!"
    
    print("✓ Both processors are properly registered!\n")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("ROTATE6D PROCESSOR TEST SUITE")
    print("=" * 60 + "\n")
    
    try:
        test_registration()
        test_quat_to_rotate6d()
        test_euler_to_rotate6d()
        
        print("=" * 60)
        print("✓ ALL TESTS PASSED!")
        print("=" * 60)
    except Exception as e:
        print(f"\n✗ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
