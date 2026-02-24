#!/usr/bin/env python
"""Tests for DimensionSelectorProcessorStep."""

import torch

from lerobot.processor.dimension_selector_processor import DimensionSelectorProcessorStep


class TestDimensionSelectorProcessorStep:
    """Tests for DimensionSelectorProcessorStep."""

    def test_basic_slice_action(self):
        """Test basic dimension slicing on action tensor."""
        step = DimensionSelectorProcessorStep(start_dim=0, end_dim=7)
        
        # Create test data: batch_size=2, dim=14
        action = torch.tensor([
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0],
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4],
        ])
        
        transition = {
            "action": action,
            "observation": {"state": torch.zeros(2, 14)},
        }
        
        result = step(transition)
        sliced_action = result["action"]
        
        expected = torch.tensor([
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        ])
        
        assert sliced_action.shape == (2, 7), f"Expected shape (2, 7), got {sliced_action.shape}"
        assert torch.allclose(sliced_action, expected), f"Expected {expected}, got {sliced_action}"
        print("✓ test_basic_slice_action passed")

    def test_slice_observation_state(self):
        """Test dimension slicing on observation state."""
        step = DimensionSelectorProcessorStep(start_dim=0, end_dim=6)
        
        state = torch.tensor([
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        ])
        
        # Use correct nested structure: observation -> state
        transition = {
            "action": torch.zeros(1, 10),
            "observation": {"state": state},
        }
        
        result = step(transition)
        sliced_state = result["observation"]["state"]
        
        expected = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
        
        assert sliced_state.shape == (1, 6), f"Expected shape (1, 6), got {sliced_state.shape}"
        assert torch.allclose(sliced_state, expected), f"Expected {expected}, got {sliced_state}"
        print("✓ test_slice_observation_state passed")

    def test_slice_3d_tensor(self):
        """Test slicing on 3D tensor (batch, time_horizon, dim)."""
        step = DimensionSelectorProcessorStep(start_dim=0, end_dim=4)
        
        # batch=2, time_horizon=3, dim=8
        action = torch.arange(48).reshape(2, 3, 8).float()
        
        transition = {
            "action": action,
            "observation": {"state": torch.zeros(2, 8)},
        }
        
        result = step(transition)
        sliced_action = result["action"]
        
        assert sliced_action.shape == (2, 3, 4), f"Expected shape (2, 3, 4), got {sliced_action.shape}"
        # Check that we got the first 4 dimensions of each timestep
        assert torch.equal(sliced_action[0, 0], action[0, 0, :4])
        print("✓ test_slice_3d_tensor passed")

    def test_different_dims_per_target(self):
        """Test different dimension ranges for different targets."""
        step = DimensionSelectorProcessorStep(
            targets={
                "action": {"start_dim": 0, "end_dim": 6},
                "observation.state": {"start_dim": 2, "end_dim": 10},
            }
        )
        
        action = torch.arange(14).float().unsqueeze(0)  # (1, 14)
        state = torch.arange(14).float().unsqueeze(0)   # (1, 14)
        
        transition = {
            "action": action,
            "observation": {"state": state},
        }
        
        result = step(transition)
        
        sliced_action = result["action"]
        sliced_state = result["observation"]["state"]
        
        assert sliced_action.shape == (1, 6), f"Action shape: expected (1, 6), got {sliced_action.shape}"
        assert sliced_state.shape == (1, 8), f"State shape: expected (1, 8), got {sliced_state.shape}"
        
        # Check values
        assert torch.equal(sliced_action, torch.arange(6).float().unsqueeze(0))
        assert torch.equal(sliced_state, torch.arange(2, 10).float().unsqueeze(0))
        print("✓ test_different_dims_per_target passed")

    def test_slice_from_middle(self):
        """Test slicing from middle of tensor."""
        step = DimensionSelectorProcessorStep(
            targets={"action": {"start_dim": 3, "end_dim": 7}}
        )
        
        action = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]])
        
        transition = {"action": action}
        
        result = step(transition)
        sliced_action = result["action"]
        
        expected = torch.tensor([[3.0, 4.0, 5.0, 6.0]])
        
        assert torch.allclose(sliced_action, expected), f"Expected {expected}, got {sliced_action}"
        print("✓ test_slice_from_middle passed")

    def test_slice_to_end(self):
        """Test slicing to end of tensor (end_dim=None)."""
        step = DimensionSelectorProcessorStep(
            targets={"action": {"start_dim": 5, "end_dim": None}}
        )
        
        action = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]])
        
        transition = {"action": action}
        
        result = step(transition)
        sliced_action = result["action"]
        
        expected = torch.tensor([[5.0, 6.0, 7.0, 8.0, 9.0]])
        
        assert torch.allclose(sliced_action, expected), f"Expected {expected}, got {sliced_action}"
        print("✓ test_slice_to_end passed")

    def test_list_targets_format(self):
        """Test that list format for targets works correctly."""
        step = DimensionSelectorProcessorStep(
            start_dim=0,
            end_dim=5,
            targets=["action", "observation.state"]
        )
        
        action = torch.arange(10).float().unsqueeze(0)
        state = torch.arange(10).float().unsqueeze(0)
        
        transition = {
            "action": action,
            "observation": {"state": state},
        }
        
        result = step(transition)
        
        assert result["action"].shape == (1, 5)
        assert result["observation"]["state"].shape == (1, 5)
        print("✓ test_list_targets_format passed")

    def test_missing_target_key(self):
        """Test that missing target key is handled gracefully."""
        step = DimensionSelectorProcessorStep(
            start_dim=0,
            end_dim=5,
            targets=["action", "nonexistent_key"]
        )
        
        action = torch.arange(10).float().unsqueeze(0)
        
        transition = {"action": action}
        
        # Should not raise an error
        result = step(transition)
        
        assert result["action"].shape == (1, 5)
        print("✓ test_missing_target_key passed")

    def test_preserves_other_keys(self):
        """Test that other keys in transition are preserved."""
        step = DimensionSelectorProcessorStep(start_dim=0, end_dim=3, targets=["action"])
        
        action = torch.arange(10).float().unsqueeze(0)
        other_data = torch.tensor([[100.0, 200.0]])
        
        transition = {
            "action": action,
            "other_key": other_data,
        }
        
        result = step(transition)
        
        assert "other_key" in result
        assert torch.equal(result["other_key"], other_data)
        print("✓ test_preserves_other_keys passed")

    def test_get_config(self):
        """Test get_config returns correct configuration."""
        step = DimensionSelectorProcessorStep(
            start_dim=2,
            end_dim=8,
            targets={"action": {"start_dim": 0, "end_dim": 6}}
        )
        
        config = step.get_config()
        
        assert config["start_dim"] == 2
        assert config["end_dim"] == 8
        assert "action" in config["targets"]
        assert config["targets"]["action"]["start_dim"] == 0
        assert config["targets"]["action"]["end_dim"] == 6
        print("✓ test_get_config passed")


class TestDimensionSelectorEdgeCases:
    """Edge case tests for DimensionSelectorProcessorStep."""

    def test_single_dimension(self):
        """Test selecting a single dimension."""
        step = DimensionSelectorProcessorStep(
            targets={"action": {"start_dim": 3, "end_dim": 4}}
        )
        
        action = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]])
        
        transition = {"action": action}
        result = step(transition)
        
        expected = torch.tensor([[3.0]])
        assert torch.allclose(result["action"], expected)
        print("✓ test_single_dimension passed")

    def test_full_range(self):
        """Test selecting full range (no change)."""
        step = DimensionSelectorProcessorStep(
            targets={"action": {"start_dim": 0, "end_dim": 6}}
        )
        
        action = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]])
        
        transition = {"action": action}
        result = step(transition)
        
        assert torch.equal(result["action"], action)
        print("✓ test_full_range passed")

    def test_batch_consistency(self):
        """Test that batch dimension is preserved correctly."""
        step = DimensionSelectorProcessorStep(start_dim=0, end_dim=4)

        batch_sizes = [1, 4, 16, 32]

        for batch_size in batch_sizes:
            action = torch.randn(batch_size, 10)
            state = torch.randn(batch_size, 10)

            transition = {
                "action": action,
                "observation": {"state": state},
            }

            result = step(transition)

            assert result["action"].shape[0] == batch_size
            assert result["observation"]["state"].shape[0] == batch_size

        print("✓ test_batch_consistency passed")


class TestDimensionSelectorMultiRange:
    """Tests for multi-range concatenation feature."""

    def test_concatenate_two_ranges(self):
        """Test concatenating two dimension ranges."""
        step = DimensionSelectorProcessorStep(
            targets={
                "observation.state": [
                    {"start_dim": 0, "end_dim": 7},
                    {"start_dim": 14, "end_dim": 21}
                ]
            }
        )

        # Create state with 22 dimensions
        state = torch.arange(22).float().unsqueeze(0)  # (1, 22)

        transition = {
            "action": torch.zeros(1, 10),
            "observation": {"state": state},
        }

        result = step(transition)
        sliced_state = result["observation"]["state"]

        # Should concatenate dims 0-6 and 14-20 (total 14 dims)
        assert sliced_state.shape == (1, 14), f"Expected shape (1, 14), got {sliced_state.shape}"

        # Check values: first 7 should be 0-6, next 7 should be 14-20
        expected = torch.cat([
            torch.arange(0, 7).float(),
            torch.arange(14, 21).float()
        ]).unsqueeze(0)

        assert torch.allclose(sliced_state, expected), f"Expected {expected}, got {sliced_state}"
        print("✓ test_concatenate_two_ranges passed")

    def test_concatenate_three_ranges(self):
        """Test concatenating three dimension ranges."""
        step = DimensionSelectorProcessorStep(
            targets={
                "action": [
                    {"start_dim": 0, "end_dim": 3},
                    {"start_dim": 7, "end_dim": 10},
                    {"start_dim": 14, "end_dim": 16}
                ]
            }
        )

        action = torch.arange(20).float().unsqueeze(0)  # (1, 20)

        transition = {"action": action}

        result = step(transition)
        sliced_action = result["action"]

        # Should concatenate dims 0-2, 7-9, 14-15 (total 8 dims)
        assert sliced_action.shape == (1, 8), f"Expected shape (1, 8), got {sliced_action.shape}"

        expected = torch.cat([
            torch.arange(0, 3).float(),
            torch.arange(7, 10).float(),
            torch.arange(14, 16).float()
        ]).unsqueeze(0)

        assert torch.allclose(sliced_action, expected), f"Expected {expected}, got {sliced_action}"
        print("✓ test_concatenate_three_ranges passed")

    def test_multi_range_with_batch(self):
        """Test multi-range concatenation with batch dimension."""
        step = DimensionSelectorProcessorStep(
            targets={
                "action": [
                    {"start_dim": 0, "end_dim": 2},
                    {"start_dim": 5, "end_dim": 7}
                ]
            }
        )

        # batch_size=3, dim=10
        action = torch.tensor([
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0],
            [20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 26.0, 27.0, 28.0, 29.0],
        ])

        transition = {"action": action}

        result = step(transition)
        sliced_action = result["action"]

        # Should concatenate dims 0-1 and 5-6 (total 4 dims)
        assert sliced_action.shape == (3, 4), f"Expected shape (3, 4), got {sliced_action.shape}"

        expected = torch.tensor([
            [0.0, 1.0, 5.0, 6.0],
            [10.0, 11.0, 15.0, 16.0],
            [20.0, 21.0, 25.0, 26.0],
        ])

        assert torch.allclose(sliced_action, expected), f"Expected {expected}, got {sliced_action}"
        print("✓ test_multi_range_with_batch passed")

    def test_multi_range_3d_tensor(self):
        """Test multi-range concatenation on 3D tensor."""
        step = DimensionSelectorProcessorStep(
            targets={
                "action": [
                    {"start_dim": 0, "end_dim": 2},
                    {"start_dim": 4, "end_dim": 6}
                ]
            }
        )

        # batch=2, time_horizon=3, dim=8
        action = torch.arange(48).reshape(2, 3, 8).float()

        transition = {"action": action}

        result = step(transition)
        sliced_action = result["action"]

        # Should concatenate dims 0-1 and 4-5 (total 4 dims)
        assert sliced_action.shape == (2, 3, 4), f"Expected shape (2, 3, 4), got {sliced_action.shape}"

        # Check first timestep of first batch
        expected_first = torch.cat([action[0, 0, 0:2], action[0, 0, 4:6]])
        assert torch.allclose(sliced_action[0, 0], expected_first)
        print("✓ test_multi_range_3d_tensor passed")

    def test_multi_range_with_none_end(self):
        """Test multi-range where last range has end_dim=None."""
        step = DimensionSelectorProcessorStep(
            targets={
                "action": [
                    {"start_dim": 0, "end_dim": 3},
                    {"start_dim": 7, "end_dim": None}
                ]
            }
        )

        action = torch.arange(12).float().unsqueeze(0)  # (1, 12)

        transition = {"action": action}

        result = step(transition)
        sliced_action = result["action"]

        # Should concatenate dims 0-2 and 7-11 (total 8 dims)
        assert sliced_action.shape == (1, 8), f"Expected shape (1, 8), got {sliced_action.shape}"

        expected = torch.cat([
            torch.arange(0, 3).float(),
            torch.arange(7, 12).float()
        ]).unsqueeze(0)

        assert torch.allclose(sliced_action, expected), f"Expected {expected}, got {sliced_action}"
        print("✓ test_multi_range_with_none_end passed")

    def test_mixed_single_and_multi_range(self):
        """Test mixing single range and multi-range targets."""
        step = DimensionSelectorProcessorStep(
            targets={
                "action": {"start_dim": 0, "end_dim": 5},
                "observation.state": [
                    {"start_dim": 0, "end_dim": 7},
                    {"start_dim": 14, "end_dim": 21}
                ]
            }
        )

        action = torch.arange(15).float().unsqueeze(0)
        state = torch.arange(22).float().unsqueeze(0)

        transition = {
            "action": action,
            "observation": {"state": state},
        }

        result = step(transition)

        # Action should be single range: 0-4 (5 dims)
        assert result["action"].shape == (1, 5)
        assert torch.allclose(result["action"], torch.arange(0, 5).float().unsqueeze(0))

        # State should be multi-range: 0-6 + 14-20 (14 dims)
        assert result["observation"]["state"].shape == (1, 14)
        expected_state = torch.cat([
            torch.arange(0, 7).float(),
            torch.arange(14, 21).float()
        ]).unsqueeze(0)
        assert torch.allclose(result["observation"]["state"], expected_state)

        print("✓ test_mixed_single_and_multi_range passed")

    def test_single_range_as_list(self):
        """Test that single range in list format works correctly."""
        step = DimensionSelectorProcessorStep(
            targets={
                "action": [{"start_dim": 2, "end_dim": 8}]
            }
        )

        action = torch.arange(10).float().unsqueeze(0)

        transition = {"action": action}

        result = step(transition)
        sliced_action = result["action"]

        assert sliced_action.shape == (1, 6)
        assert torch.allclose(sliced_action, torch.arange(2, 8).float().unsqueeze(0))
        print("✓ test_single_range_as_list passed")


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("Testing DimensionSelectorProcessorStep")
    print("=" * 60)

    test_basic = TestDimensionSelectorProcessorStep()
    test_basic.test_basic_slice_action()
    test_basic.test_slice_observation_state()
    test_basic.test_slice_3d_tensor()
    test_basic.test_different_dims_per_target()
    test_basic.test_slice_from_middle()
    test_basic.test_slice_to_end()
    test_basic.test_list_targets_format()
    test_basic.test_missing_target_key()
    test_basic.test_preserves_other_keys()
    test_basic.test_get_config()

    print("\n" + "=" * 60)
    print("Testing Edge Cases")
    print("=" * 60)

    test_edge = TestDimensionSelectorEdgeCases()
    test_edge.test_single_dimension()
    test_edge.test_full_range()
    test_edge.test_batch_consistency()

    print("\n" + "=" * 60)
    print("Testing Multi-Range Concatenation")
    print("=" * 60)

    test_multi = TestDimensionSelectorMultiRange()
    test_multi.test_concatenate_two_ranges()
    test_multi.test_concatenate_three_ranges()
    test_multi.test_multi_range_with_batch()
    test_multi.test_multi_range_3d_tensor()
    test_multi.test_multi_range_with_none_end()
    test_multi.test_mixed_single_and_multi_range()
    test_multi.test_single_range_as_list()

    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
