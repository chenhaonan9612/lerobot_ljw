# DimensionSelectorProcessorStep Multi-Range Support

**Date:** 2026-02-04
**Status:** Implemented and Tested

## Overview

Enhanced `DimensionSelectorProcessorStep` to support selecting and concatenating multiple dimension ranges from tensors. This allows extracting non-contiguous dimensions and combining them in a specified order.

## Motivation

When processing robot data, we often need to select specific dimensions that are not contiguous. For example:
- Joint positions: dimensions 0-6
- Hand joint positions: dimensions 14-20

Previously, we could only select a single contiguous range. Now we can select multiple ranges and concatenate them.

## Implementation

### Changes to `DimensionSelectorProcessorStep`

1. **Updated type signature** to accept list of dimension ranges:
   ```python
   targets: dict[str, dict[str, int] | list[dict[str, int]] | None] | list[str] | None
   ```

2. **Normalized targets** in `__post_init__`:
   - Converts single dict to list of dicts
   - Stores normalized format in `_normalized_targets`

3. **Updated `_slice_target` method**:
   - Accepts `config_list` instead of single `start_dim`/`end_dim`
   - Slices each range separately
   - Concatenates all sliced parts along last dimension using `torch.cat`

4. **Updated `transform_features` method**:
   - Calculates total dimension size from all ranges
   - Updates feature shapes accordingly

## Usage Examples

### Single Range (Backward Compatible)
```python
DimensionSelectorProcessorStep(
    targets={
        "action": {"start_dim": 8, "end_dim": None},
        "observation.state": {"start_dim": 0, "end_dim": 7},
    }
)
```

### Multiple Ranges (New Feature)
```python
DimensionSelectorProcessorStep(
    targets={
        "observation.state": [
            {"start_dim": 0, "end_dim": 7},    # Joint positions
            {"start_dim": 14, "end_dim": 21}   # Hand joint positions
        ],
    }
)
```

### Mixed Single and Multi-Range
```python
DimensionSelectorProcessorStep(
    targets={
        "action": {"start_dim": 0, "end_dim": 5},  # Single range
        "observation.state": [                      # Multi-range
            {"start_dim": 0, "end_dim": 7},
            {"start_dim": 14, "end_dim": 21}
        ]
    }
)
```

## Test Coverage

Added comprehensive test suite in `tests/processor/test_dimension_selector_processor.py`:

### Basic Tests (10 tests)
- Single range slicing
- Different dimensions per target
- 3D tensor support
- Edge cases

### Multi-Range Tests (7 tests)
- Two-range concatenation
- Three-range concatenation
- Multi-range with batch dimension
- Multi-range with 3D tensors
- Multi-range with `end_dim=None`
- Mixed single and multi-range targets
- Single range in list format

**All 17 tests pass successfully.**

## Example Use Case

For the Pick_Water_Miracle dataset:
- Original `observation.state`: 22 dimensions
  - [0-6]: Joint positions
  - [7-13]: End effector pose
  - [14-20]: Hand joint positions
  - [21]: Grasp type

To extract only joint positions and hand joint positions:
```python
DimensionSelectorProcessorStep(
    targets={
        "observation.state": [
            {"start_dim": 0, "end_dim": 7},    # dims 0-6
            {"start_dim": 14, "end_dim": 21}   # dims 14-20
        ]
    }
)
```

Result: 14-dimensional tensor with joint positions followed by hand joint positions.

## Backward Compatibility

✓ Fully backward compatible with existing code
- Single dict format still works
- List of strings format still works
- Default behavior unchanged

## Files Modified

1. `src/lerobot/processor/dimension_selector_processor.py`
   - Added multi-range support
   - Updated documentation

2. `tests/processor/test_dimension_selector_processor.py`
   - Added 7 new tests for multi-range functionality

3. `tools/dataset/configs/multi_step_example.py`
   - Updated example to show multi-range usage

## Verification

```bash
conda run -n lerobot python tests/processor/test_dimension_selector_processor.py
```

All 17 tests pass ✓
