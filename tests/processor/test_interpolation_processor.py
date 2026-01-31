#!/usr/bin/env python
"""Tests for ActionInterpolationProcessorStep."""

import torch

from lerobot.processor.interpolation_processor import ActionInterpolationProcessorStep
from lerobot.processor.core import TransitionKey


class TestActionInterpolationProcessorStep:
    """Tests for ActionInterpolationProcessorStep."""

    def test_basic_interpolation_2d(self):
        """Test basic interpolation with 2D input (T, D)."""
        step = ActionInterpolationProcessorStep(
            fps=30.0,
            action_horizon=1.0,
            num_actions=10,
        )

        # Create linear action sequence: 30 frames at 30fps = 1 second
        # Action goes from [0, 0] to [1, 1] linearly
        T, D = 30, 2
        action = torch.zeros(T, D)
        for i in range(T):
            action[i] = torch.tensor([i / (T - 1), i / (T - 1)])

        transition = {TransitionKey.ACTION: action}
        result = step(transition)

        interpolated = result[TransitionKey.ACTION]

        # Output should be (num_actions + 1, D) = (11, 2)
        assert interpolated.shape == (11, D), f"Expected (11, 2), got {interpolated.shape}"

        # First point should be [0, 0]
        assert torch.allclose(interpolated[0], torch.tensor([0.0, 0.0]), atol=1e-5)

        # Last point should be close to [1, 1] (at t=1.0s)
        assert torch.allclose(interpolated[-1], torch.tensor([1.0, 1.0]), atol=1e-2)

        print("✓ test_basic_interpolation_2d passed")

    def test_basic_interpolation_3d(self):
        """Test interpolation with 3D input (B, T, D)."""
        step = ActionInterpolationProcessorStep(
            fps=30.0,
            action_horizon=1.0,
            num_actions=10,
        )

        # Create batched input: (B=2, T=30, D=3)
        B, T, D = 2, 30, 3
        action = torch.zeros(B, T, D)
        for b in range(B):
            for i in range(T):
                action[b, i] = torch.tensor([i / (T - 1), i / (T - 1), i / (T - 1)]) * (b + 1)

        transition = {TransitionKey.ACTION: action}
        result = step(transition)

        interpolated = result[TransitionKey.ACTION]

        # Output should be (B, num_actions + 1, D) = (2, 11, 3)
        assert interpolated.shape == (B, 11, D), f"Expected (2, 11, 3), got {interpolated.shape}"

        # Check batch 0: should go from [0,0,0] to [1,1,1]
        assert torch.allclose(interpolated[0, 0], torch.tensor([0.0, 0.0, 0.0]), atol=1e-5)
        assert torch.allclose(interpolated[0, -1], torch.tensor([1.0, 1.0, 1.0]), atol=1e-2)

        # Check batch 1: should go from [0,0,0] to [2,2,2]
        assert torch.allclose(interpolated[1, 0], torch.tensor([0.0, 0.0, 0.0]), atol=1e-5)
        assert torch.allclose(interpolated[1, -1], torch.tensor([2.0, 2.0, 2.0]), atol=1e-2)

        print("✓ test_basic_interpolation_3d passed")

    def test_action_horizon_clipping(self):
        """Test that action_horizon is clipped to available data."""
        step = ActionInterpolationProcessorStep(
            fps=30.0,
            action_horizon=2.0,  # Request 2 seconds
            num_actions=20,
        )

        # Only 15 frames at 30fps = 0.5 seconds of data
        T, D = 15, 2
        action = torch.zeros(T, D)
        for i in range(T):
            action[i] = torch.tensor([i, i * 2])

        transition = {TransitionKey.ACTION: action}
        result = step(transition)

        interpolated = result[TransitionKey.ACTION]

        # Should still output (num_actions + 1, D)
        assert interpolated.shape == (21, D)

        # Last point should be at max available time (~0.47s), not 2.0s
        # Values should be close to the last input frame
        assert torch.allclose(interpolated[-1], action[-1], atol=1e-2)

        print("✓ test_action_horizon_clipping passed")

    def test_static_detection(self):
        """Test static sample detection."""
        step = ActionInterpolationProcessorStep(
            fps=30.0,
            action_horizon=1.0,
            num_actions=10,
            skip_static_threshold=1e-5,
        )

        # Create static action (all same values)
        T, D = 30, 2
        action = torch.ones(T, D) * 0.5

        transition = {TransitionKey.ACTION: action}
        result = step(transition)

        # Should have is_static_sample flag
        assert "is_static_sample" in result
        assert result["is_static_sample"].item() == True

        print("✓ test_static_detection passed")

    def test_non_static_detection(self):
        """Test that moving samples are not marked as static."""
        step = ActionInterpolationProcessorStep(
            fps=30.0,
            action_horizon=1.0,
            num_actions=10,
            skip_static_threshold=1e-5,
        )

        # Create moving action
        T, D = 30, 2
        action = torch.zeros(T, D)
        for i in range(T):
            action[i] = torch.tensor([i * 0.1, i * 0.1])

        transition = {TransitionKey.ACTION: action}
        result = step(transition)

        # Should have is_static_sample flag = False
        assert "is_static_sample" in result
        assert result["is_static_sample"].item() == False

        print("✓ test_non_static_detection passed")

    def test_missing_action(self):
        """Test that missing action returns unchanged transition."""
        step = ActionInterpolationProcessorStep(
            fps=30.0,
            action_horizon=1.0,
            num_actions=10,
        )

        transition = {"other_key": torch.tensor([1, 2, 3])}
        result = step(transition)

        assert TransitionKey.ACTION not in result
        assert "other_key" in result

        print("✓ test_missing_action passed")

    def test_interpolation_accuracy(self):
        """Test interpolation accuracy with known values."""
        step = ActionInterpolationProcessorStep(
            fps=10.0,  # 10 fps for easy calculation
            action_horizon=1.0,
            num_actions=10,  # 11 output points over 1 second
        )

        # 11 input frames at 10fps = 1.1 seconds
        # Values: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        T, D = 11, 1
        action = torch.arange(T, dtype=torch.float32).unsqueeze(-1)

        transition = {TransitionKey.ACTION: action}
        result = step(transition)

        interpolated = result[TransitionKey.ACTION]

        # Output times: [0, 0.1, 0.2, ..., 1.0] seconds
        # At 10fps, these correspond exactly to input frames 0-10
        # So output should be [0, 1, 2, ..., 10]
        expected = torch.arange(11, dtype=torch.float32).unsqueeze(-1)

        assert torch.allclose(interpolated, expected, atol=1e-5), \
            f"Expected {expected.squeeze()}, got {interpolated.squeeze()}"

        print("✓ test_interpolation_accuracy passed")


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("Testing ActionInterpolationProcessorStep")
    print("=" * 60)

    test = TestActionInterpolationProcessorStep()
    test.test_basic_interpolation_2d()
    test.test_basic_interpolation_3d()
    test.test_action_horizon_clipping()
    test.test_static_detection()
    test.test_non_static_detection()
    test.test_missing_action()
    test.test_interpolation_accuracy()

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
