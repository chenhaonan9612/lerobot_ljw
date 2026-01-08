#!/usr/bin/env python
"""Tests for RelativeActionProcessor."""

import torch

from lerobot.processor.relative_action_processor import (
    AbsoluteToRelativeActionProcessorStep,
    RelativeToAbsoluteActionProcessorStep,
)
from lerobot.processor.core import TransitionKey
from lerobot.utils.constants import OBS_STATE


class TestAbsoluteToRelativeActionProcessorStep:
    """Tests for AbsoluteToRelativeActionProcessorStep."""

    def test_basic_conversion_2d(self):
        """Test basic absolute to relative conversion with 2D tensors."""
        step = AbsoluteToRelativeActionProcessorStep()
        
        # Create test data: batch_size=2, dim=7
        current_state = torch.tensor([
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5],
        ])
        absolute_action = torch.tensor([
            [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        ])
        
        transition = {
            TransitionKey.OBSERVATION: {OBS_STATE: current_state},
            TransitionKey.ACTION: absolute_action,
        }
        
        result = step(transition)
        relative_action = result[TransitionKey.ACTION]
        
        # Expected: absolute_action - current_state
        expected = torch.tensor([
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        ])
        
        assert torch.allclose(relative_action, expected), f"Expected {expected}, got {relative_action}"
        print("✓ test_basic_conversion_2d passed")

    def test_conversion_3d_action(self):
        """Test conversion with 3D action tensor (batch, time_horizon, dim)."""
        step = AbsoluteToRelativeActionProcessorStep()
        
        # Create test data: batch_size=2, time_horizon=3, dim=4
        current_state = torch.tensor([
            [1.0, 2.0, 3.0, 4.0],
            [0.0, 0.0, 0.0, 0.0],
        ])
        absolute_action = torch.tensor([
            [[2.0, 3.0, 4.0, 5.0], [3.0, 4.0, 5.0, 6.0], [4.0, 5.0, 6.0, 7.0]],
            [[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], [3.0, 3.0, 3.0, 3.0]],
        ])
        
        transition = {
            TransitionKey.OBSERVATION: {OBS_STATE: current_state},
            TransitionKey.ACTION: absolute_action,
        }
        
        result = step(transition)
        relative_action = result[TransitionKey.ACTION]
        
        # Expected: absolute_action - current_state (broadcasted)
        expected = torch.tensor([
            [[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], [3.0, 3.0, 3.0, 3.0]],
            [[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0], [3.0, 3.0, 3.0, 3.0]],
        ])
        
        assert torch.allclose(relative_action, expected), f"Expected {expected}, got {relative_action}"
        print("✓ test_conversion_3d_action passed")

    def test_missing_observation(self):
        """Test that missing observation returns unchanged transition."""
        step = AbsoluteToRelativeActionProcessorStep()
        
        action = torch.tensor([[1.0, 2.0, 3.0]])
        transition = {
            TransitionKey.ACTION: action,
        }
        
        result = step(transition)
        
        assert torch.equal(result[TransitionKey.ACTION], action)
        print("✓ test_missing_observation passed")

    def test_missing_action(self):
        """Test that missing action returns unchanged transition."""
        step = AbsoluteToRelativeActionProcessorStep()
        
        current_state = torch.tensor([[1.0, 2.0, 3.0]])
        transition = {
            TransitionKey.OBSERVATION: {OBS_STATE: current_state},
        }
        
        result = step(transition)
        
        assert TransitionKey.ACTION not in result
        print("✓ test_missing_action passed")

    def test_device_consistency(self):
        """Test that tensors stay on the same device."""
        step = AbsoluteToRelativeActionProcessorStep()
        
        current_state = torch.tensor([[1.0, 2.0, 3.0]])
        action = torch.tensor([[2.0, 4.0, 6.0]])
        
        transition = {
            TransitionKey.OBSERVATION: {OBS_STATE: current_state},
            TransitionKey.ACTION: action,
        }
        
        result = step(transition)
        
        assert result[TransitionKey.ACTION].device == action.device
        print("✓ test_device_consistency passed")


class TestRelativeToAbsoluteActionProcessorStep:
    """Tests for RelativeToAbsoluteActionProcessorStep."""

    def test_basic_conversion_2d(self):
        """Test basic relative to absolute conversion with 2D tensors."""
        step = RelativeToAbsoluteActionProcessorStep()
        
        current_state = torch.tensor([
            [1.0, 2.0, 3.0, 4.0],
            [0.5, 1.5, 2.5, 3.5],
        ])
        relative_action = torch.tensor([
            [1.0, 1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5, 0.5],
        ])
        
        transition = {
            TransitionKey.OBSERVATION: {OBS_STATE: current_state},
            TransitionKey.ACTION: relative_action,
        }
        
        result = step(transition)
        absolute_action = result[TransitionKey.ACTION]
        
        # Expected: relative_action + current_state
        expected = torch.tensor([
            [2.0, 3.0, 4.0, 5.0],
            [1.0, 2.0, 3.0, 4.0],
        ])
        
        assert torch.allclose(absolute_action, expected), f"Expected {expected}, got {absolute_action}"
        print("✓ test_basic_conversion_2d passed")

    def test_conversion_3d_action(self):
        """Test conversion with 3D action tensor."""
        step = RelativeToAbsoluteActionProcessorStep()
        
        current_state = torch.tensor([
            [1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0],
        ])
        relative_action = torch.tensor([
            [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
            [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
        ])
        
        transition = {
            TransitionKey.OBSERVATION: {OBS_STATE: current_state},
            TransitionKey.ACTION: relative_action,
        }
        
        result = step(transition)
        absolute_action = result[TransitionKey.ACTION]
        
        expected = torch.tensor([
            [[2.0, 3.0, 4.0], [3.0, 4.0, 5.0]],
            [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
        ])
        
        assert torch.allclose(absolute_action, expected), f"Expected {expected}, got {absolute_action}"
        print("✓ test_conversion_3d_action passed")


class TestRoundTrip:
    """Test that absolute -> relative -> absolute gives back original."""

    def test_roundtrip_2d(self):
        """Test round-trip conversion with 2D tensors."""
        abs_to_rel = AbsoluteToRelativeActionProcessorStep()
        rel_to_abs = RelativeToAbsoluteActionProcessorStep()
        
        current_state = torch.tensor([
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        ])
        original_action = torch.tensor([
            [2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5],
            [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7],
        ])
        
        transition = {
            TransitionKey.OBSERVATION: {OBS_STATE: current_state},
            TransitionKey.ACTION: original_action.clone(),
        }
        
        # Convert to relative
        relative_transition = abs_to_rel(transition)
        
        # Convert back to absolute
        relative_transition[TransitionKey.OBSERVATION] = {OBS_STATE: current_state}
        recovered_transition = rel_to_abs(relative_transition)
        
        recovered_action = recovered_transition[TransitionKey.ACTION]
        
        assert torch.allclose(recovered_action, original_action, atol=1e-6), \
            f"Round-trip failed: expected {original_action}, got {recovered_action}"
        print("✓ test_roundtrip_2d passed")

    def test_roundtrip_3d(self):
        """Test round-trip conversion with 3D tensors."""
        abs_to_rel = AbsoluteToRelativeActionProcessorStep()
        rel_to_abs = RelativeToAbsoluteActionProcessorStep()
        
        current_state = torch.tensor([
            [1.0, 2.0, 3.0],
        ])
        original_action = torch.tensor([
            [[2.0, 3.0, 4.0], [3.0, 4.0, 5.0], [4.0, 5.0, 6.0]],
        ])
        
        transition = {
            TransitionKey.OBSERVATION: {OBS_STATE: current_state},
            TransitionKey.ACTION: original_action.clone(),
        }
        
        # Convert to relative
        relative_transition = abs_to_rel(transition)
        
        # Convert back to absolute
        relative_transition[TransitionKey.OBSERVATION] = {OBS_STATE: current_state}
        recovered_transition = rel_to_abs(relative_transition)
        
        recovered_action = recovered_transition[TransitionKey.ACTION]
        
        assert torch.allclose(recovered_action, original_action, atol=1e-6), \
            f"Round-trip failed: expected {original_action}, got {recovered_action}"
        print("✓ test_roundtrip_3d passed")


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("Testing AbsoluteToRelativeActionProcessorStep")
    print("=" * 60)
    
    test_abs_to_rel = TestAbsoluteToRelativeActionProcessorStep()
    test_abs_to_rel.test_basic_conversion_2d()
    test_abs_to_rel.test_conversion_3d_action()
    test_abs_to_rel.test_missing_observation()
    test_abs_to_rel.test_missing_action()
    test_abs_to_rel.test_device_consistency()
    
    print("\n" + "=" * 60)
    print("Testing RelativeToAbsoluteActionProcessorStep")
    print("=" * 60)
    
    test_rel_to_abs = TestRelativeToAbsoluteActionProcessorStep()
    test_rel_to_abs.test_basic_conversion_2d()
    test_rel_to_abs.test_conversion_3d_action()
    
    print("\n" + "=" * 60)
    print("Testing Round-Trip Conversion")
    print("=" * 60)
    
    test_roundtrip = TestRoundTrip()
    test_roundtrip.test_roundtrip_2d()
    test_roundtrip.test_roundtrip_3d()
    
    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
