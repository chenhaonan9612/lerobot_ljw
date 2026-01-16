#!/usr/bin/env python
"""Tests for DimensionExpanderProcessorStep."""

import torch

from lerobot.processor.dimension_expander_processor import DimensionExpanderProcessorStep


class TestDimensionExpanderProcessorStep:
    """Tests for DimensionExpanderProcessorStep."""

    def test_basic_expand_action(self):
        """Test basic dimension expansion on action tensor."""
        step = DimensionExpanderProcessorStep(
            original_dim=14,
            start_dim=7,
            end_dim=None,
            fill_value=-1.0,
        )

        # Create test data: batch_size=2, dim=7 (reduced from 14)
        action = torch.tensor([
            [7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
            [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3],
        ])

        transition = {"action": action}

        result = step(transition)
        expanded_action = result["action"]

        assert expanded_action.shape == (2, 14), f"Expected shape (2, 14), got {expanded_action.shape}"
        # Check fill values at positions 0-6
        assert torch.all(expanded_action[:, :7] == -1.0), "Positions 0-6 should be -1"
        # Check original values at positions 7-13
        assert torch.allclose(expanded_action[:, 7:], action), "Positions 7-13 should match input"
        print("✓ test_basic_expand_action passed")

    def test_expand_from_start(self):
        """Test expansion when data was selected from start (start_dim=0)."""
        step = DimensionExpanderProcessorStep(
            original_dim=14,
            start_dim=0,
            end_dim=7,
            fill_value=-1.0,
        )

        action = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])

        transition = {"action": action}

        result = step(transition)
        expanded_action = result["action"]

        expected = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0]])

        assert expanded_action.shape == (1, 14), f"Expected shape (1, 14), got {expanded_action.shape}"
        assert torch.allclose(expanded_action, expected), f"Expected {expected}, got {expanded_action}"
        print("✓ test_expand_from_start passed")

    def test_expand_from_middle(self):
        """Test expansion when data was selected from middle."""
        step = DimensionExpanderProcessorStep(
            original_dim=10,
            start_dim=3,
            end_dim=7,
            fill_value=-1.0,
        )

        action = torch.tensor([[3.0, 4.0, 5.0, 6.0]])

        transition = {"action": action}

        result = step(transition)
        expanded_action = result["action"]

        expected = torch.tensor([[-1.0, -1.0, -1.0, 3.0, 4.0, 5.0, 6.0, -1.0, -1.0, -1.0]])

        assert expanded_action.shape == (1, 10), f"Expected shape (1, 10), got {expanded_action.shape}"
        assert torch.allclose(expanded_action, expected), f"Expected {expected}, got {expanded_action}"
        print("✓ test_expand_from_middle passed")

    def test_expand_3d_tensor(self):
        """Test expansion on 3D tensor (batch, time_horizon, dim)."""
        step = DimensionExpanderProcessorStep(
            original_dim=8,
            start_dim=0,
            end_dim=4,
            fill_value=-1.0,
        )

        # batch=2, time_horizon=3, dim=4
        action = torch.arange(24).reshape(2, 3, 4).float()

        transition = {"action": action}

        result = step(transition)
        expanded_action = result["action"]

        assert expanded_action.shape == (2, 3, 8), f"Expected shape (2, 3, 8), got {expanded_action.shape}"
        # Check that first 4 dimensions match original
        assert torch.equal(expanded_action[..., :4], action)
        # Check that last 4 dimensions are -1
        assert torch.all(expanded_action[..., 4:] == -1.0)
        print("✓ test_expand_3d_tensor passed")

    def test_custom_fill_value(self):
        """Test expansion with custom fill value."""
        step = DimensionExpanderProcessorStep(
            original_dim=10,
            start_dim=5,
            end_dim=None,
            fill_value=0.0,
        )

        action = torch.tensor([[5.0, 6.0, 7.0, 8.0, 9.0]])

        transition = {"action": action}

        result = step(transition)
        expanded_action = result["action"]

        # Check fill values are 0.0
        assert torch.all(expanded_action[:, :5] == 0.0), "Positions 0-4 should be 0.0"
        assert torch.allclose(expanded_action[:, 5:], action), "Positions 5-9 should match input"
        print("✓ test_custom_fill_value passed")

    def test_different_configs_per_target(self):
        """Test different configurations for different targets."""
        step = DimensionExpanderProcessorStep(
            targets={
                "action": {"original_dim": 14, "start_dim": 7, "end_dim": None, "fill_value": -1.0},
            }
        )

        action = torch.arange(7).float().unsqueeze(0)  # (1, 7)

        transition = {"action": action}

        result = step(transition)

        expanded_action = result["action"]

        assert expanded_action.shape == (1, 14), f"Action shape: expected (1, 14), got {expanded_action.shape}"
        assert torch.all(expanded_action[:, :7] == -1.0)
        assert torch.equal(expanded_action[:, 7:], action)
        print("✓ test_different_configs_per_target passed")

    def test_list_targets_format(self):
        """Test that list format for targets works correctly."""
        step = DimensionExpanderProcessorStep(
            original_dim=10,
            start_dim=5,
            end_dim=None,
            fill_value=-1.0,
            targets=["action"]
        )

        action = torch.arange(5).float().unsqueeze(0)

        transition = {"action": action}

        result = step(transition)

        assert result["action"].shape == (1, 10)
        print("✓ test_list_targets_format passed")

    def test_missing_target_key(self):
        """Test that missing target key is handled gracefully."""
        step = DimensionExpanderProcessorStep(
            original_dim=10,
            start_dim=0,
            end_dim=5,
            fill_value=-1.0,
            targets=["action", "nonexistent_key"]
        )

        action = torch.arange(5).float().unsqueeze(0)

        transition = {"action": action}

        # Should not raise an error
        result = step(transition)

        assert result["action"].shape == (1, 10)
        print("✓ test_missing_target_key passed")

    def test_preserves_other_keys(self):
        """Test that other keys in transition are preserved."""
        step = DimensionExpanderProcessorStep(
            original_dim=10,
            start_dim=0,
            end_dim=3,
            fill_value=-1.0,
            targets=["action"]
        )

        action = torch.arange(3).float().unsqueeze(0)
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
        step = DimensionExpanderProcessorStep(
            original_dim=14,
            start_dim=7,
            end_dim=None,
            fill_value=-1.0,
            targets={"action": {"original_dim": 14, "start_dim": 7, "end_dim": None, "fill_value": -1.0}}
        )

        config = step.get_config()

        assert config["original_dim"] == 14
        assert config["start_dim"] == 7
        assert config["end_dim"] is None
        assert config["fill_value"] == -1.0
        assert "action" in config["targets"]
        print("✓ test_get_config passed")


class TestDimensionExpanderEdgeCases:
    """Edge case tests for DimensionExpanderProcessorStep."""

    def test_single_dimension(self):
        """Test expanding a single dimension."""
        step = DimensionExpanderProcessorStep(
            original_dim=6,
            start_dim=3,
            end_dim=4,
            fill_value=-1.0,
            targets=["action"]
        )

        action = torch.tensor([[3.0]])

        transition = {"action": action}
        result = step(transition)

        expected = torch.tensor([[-1.0, -1.0, -1.0, 3.0, -1.0, -1.0]])
        assert torch.allclose(result["action"], expected)
        print("✓ test_single_dimension passed")

    def test_batch_consistency(self):
        """Test that batch dimension is preserved correctly."""
        step = DimensionExpanderProcessorStep(
            original_dim=10,
            start_dim=0,
            end_dim=4,
            fill_value=-1.0,
        )

        batch_sizes = [1, 4, 16, 32]

        for batch_size in batch_sizes:
            action = torch.randn(batch_size, 4)

            transition = {"action": action}

            result = step(transition)

            assert result["action"].shape[0] == batch_size
            assert result["action"].shape[1] == 10

        print("✓ test_batch_consistency passed")

    def test_dtype_preservation(self):
        """Test that dtype is preserved after expansion."""
        step = DimensionExpanderProcessorStep(
            original_dim=10,
            start_dim=0,
            end_dim=5,
            fill_value=-1.0,
        )

        for dtype in [torch.float32, torch.float64, torch.float16]:
            action = torch.randn(2, 5, dtype=dtype)
            transition = {"action": action}
            result = step(transition)
            assert result["action"].dtype == dtype, f"Expected dtype {dtype}, got {result['action'].dtype}"

        print("✓ test_dtype_preservation passed")

    def test_device_preservation(self):
        """Test that device is preserved after expansion."""
        step = DimensionExpanderProcessorStep(
            original_dim=10,
            start_dim=0,
            end_dim=5,
            fill_value=-1.0,
        )

        action = torch.randn(2, 5)
        transition = {"action": action}
        result = step(transition)
        assert result["action"].device == action.device

        print("✓ test_device_preservation passed")


class TestDimensionSelectorExpanderRoundTrip:
    """Test that DimensionSelector and DimensionExpander are inverses."""

    def test_roundtrip_end_slice(self):
        """Test roundtrip: select end dims then expand back."""
        from lerobot.processor.dimension_selector_processor import DimensionSelectorProcessorStep

        selector = DimensionSelectorProcessorStep(
            targets={"action": {"start_dim": 7, "end_dim": None}}
        )
        expander = DimensionExpanderProcessorStep(
            original_dim=14,
            start_dim=7,
            end_dim=None,
            fill_value=-1.0,
            targets=["action"]
        )

        # Original action
        original_action = torch.arange(14).float().unsqueeze(0)
        transition = {"action": original_action.clone()}

        # Select -> Expand
        selected = selector(transition)
        expanded = expander(selected)

        # Check that selected dimensions are restored
        assert expanded["action"].shape == (1, 14)
        assert torch.equal(expanded["action"][:, 7:], original_action[:, 7:])
        # Check that non-selected dimensions are filled with -1
        assert torch.all(expanded["action"][:, :7] == -1.0)
        print("✓ test_roundtrip_end_slice passed")

    def test_roundtrip_start_slice(self):
        """Test roundtrip: select start dims then expand back."""
        from lerobot.processor.dimension_selector_processor import DimensionSelectorProcessorStep

        selector = DimensionSelectorProcessorStep(
            targets={"action": {"start_dim": 0, "end_dim": 7}}
        )
        expander = DimensionExpanderProcessorStep(
            original_dim=14,
            start_dim=0,
            end_dim=7,
            fill_value=-1.0,
            targets=["action"]
        )

        original_action = torch.arange(14).float().unsqueeze(0)
        transition = {"action": original_action.clone()}

        selected = selector(transition)
        expanded = expander(selected)

        assert expanded["action"].shape == (1, 14)
        assert torch.equal(expanded["action"][:, :7], original_action[:, :7])
        assert torch.all(expanded["action"][:, 7:] == -1.0)
        print("✓ test_roundtrip_start_slice passed")


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("Testing DimensionExpanderProcessorStep")
    print("=" * 60)

    test_basic = TestDimensionExpanderProcessorStep()
    test_basic.test_basic_expand_action()
    test_basic.test_expand_from_start()
    test_basic.test_expand_from_middle()
    test_basic.test_expand_3d_tensor()
    test_basic.test_custom_fill_value()
    test_basic.test_different_configs_per_target()
    test_basic.test_list_targets_format()
    test_basic.test_missing_target_key()
    test_basic.test_preserves_other_keys()
    test_basic.test_get_config()

    print("\n" + "=" * 60)
    print("Testing Edge Cases")
    print("=" * 60)

    test_edge = TestDimensionExpanderEdgeCases()
    test_edge.test_single_dimension()
    test_edge.test_batch_consistency()
    test_edge.test_dtype_preservation()
    test_edge.test_device_preservation()

    print("\n" + "=" * 60)
    print("Testing Roundtrip (Selector + Expander)")
    print("=" * 60)

    test_roundtrip = TestDimensionSelectorExpanderRoundTrip()
    test_roundtrip.test_roundtrip_end_slice()
    test_roundtrip.test_roundtrip_start_slice()

    print("\n" + "=" * 60)
    print("All tests passed! ✓")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
