# Dataset Preprocessing: Static Frame Filter & Action Interpolation

## Overview

This feature adds two data preprocessing capabilities:

1. **Static Frame Filter** - A script to remove static frames from datasets
2. **Action Interpolation** - A ProcessorStep for runtime action chunk interpolation

## Problem Statement

When training robot policies, datasets often contain:
- Static/idle frames where the robot isn't moving
- Action data at fixed frame rates that may not match policy requirements

These issues can degrade training quality and require flexible action trajectory generation.

## Solution

### 1. Static Frame Filter Script

**Location**: `src/lerobot/scripts/filter_static_frames.py`

**Purpose**: Pre-process datasets to remove frames where action change is below threshold.

**Logic**:
```python
# Frame i is static if:
max(abs(action[i+1] - action[i])) < threshold
```

**Usage**:
```bash
python -m lerobot.scripts.filter_static_frames \
    --source-path /data/original \
    --output-path /data/filtered \
    --repo-id user/filtered_dataset \
    --threshold 1e-5
```

**Output**: New LeRobotDataset with static frames removed, statistics recomputed.

### 2. Action Interpolation ProcessorStep

**Location**: `src/lerobot/processor/interpolation_processor.py`

**Purpose**: Runtime interpolation of action chunks during training.

**Parameters**:
- `fps`: Input data frame rate (default: 30.0)
- `action_horizon`: Time window in seconds (default: 1.0)
- `num_actions`: Output action count (default: 50)
- `skip_static_threshold`: Static detection threshold (default: 0, disabled)

**Usage**:
```python
from lerobot.processor import ActionInterpolationProcessorStep

step = ActionInterpolationProcessorStep(
    fps=30.0,
    action_horizon=1.0,
    num_actions=50,
)

# Input: action chunk (B, T_in, D) from delta_timestamps
# Output: interpolated (B, num_actions+1, D)
result = step(transition)
```

## Design Decisions

1. **Static filter as script, interpolation as ProcessorStep**
   - Static filtering changes dataset structure (removes frames)
   - Interpolation is a runtime transformation on loaded data

2. **Linear interpolation only**
   - Simple and sufficient for most robotics applications
   - Can extend to cubic/spline later if needed

3. **Preserve LeRobot compatibility**
   - No changes to core Dataset code
   - Works with existing `delta_timestamps` mechanism

## Workflow

Recommended processing order:

```
Original Dataset
      ↓
[filter_static_frames.py]  ← Remove static frames
      ↓
Filtered Dataset
      ↓
[Training with ActionInterpolationProcessorStep]  ← Runtime interpolation
      ↓
Policy
```

## Files Changed

- `src/lerobot/processor/interpolation_processor.py` (new)
- `src/lerobot/scripts/filter_static_frames.py` (new)
- `src/lerobot/processor/__init__.py` (updated exports)
- `tests/processor/test_interpolation_processor.py` (new)

## Testing

```bash
# Run interpolation processor tests
python tests/processor/test_interpolation_processor.py
```
