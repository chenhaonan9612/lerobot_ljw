# Fix: convert_dataset_with_processors.py Multi-Range Support

**Date:** 2026-02-04
**Status:** Fixed

## Problem

After implementing multi-range support in `DimensionSelectorProcessorStep`, the `convert_dataset_with_processors.py` script failed with:

```
AttributeError: 'list' object has no attribute 'get'
```

This occurred in the `_fix_names_for_dimension_selectors` function at line 210, which assumed `target_config` was always a dict.

## Root Cause

The `_fix_names_for_dimension_selectors` helper function was not updated to handle the new multi-range format where `target_config` can be a list of dicts instead of a single dict.

## Solution

Updated `_fix_names_for_dimension_selectors` in `convert_dataset_with_processors.py` to:

1. **Normalize config format**: Convert both single dict and list of dicts to a unified list format
2. **Iterate through ranges**: Process each range configuration in the list
3. **Concatenate names**: Collect feature names from all ranges in order

### Code Changes

```python
# Before (line 210-211)
start_dim = target_config.get("start_dim", default_start)
end_dim = target_config.get("end_dim", default_end)

# After (lines 210-239)
# Normalize to list format (handle both single dict and list of dicts)
if target_config is None:
    config_list = [{}]
elif isinstance(target_config, dict):
    config_list = [target_config]
else:
    config_list = target_config

# ... (feature key determination)

# Collect names from all ranges and concatenate
new_names = []
for config in config_list:
    start_dim = config.get("start_dim", default_start)
    end_dim = config.get("end_dim", default_end)
    if end_dim is None:
        new_names.extend(src_names[start_dim:])
    else:
        new_names.extend(src_names[start_dim:end_dim])
output_features[feat_key]["names"] = new_names
```

## Backward Compatibility

✓ Fully backward compatible
- Single dict format still works
- None values handled
- Default dimensions respected

## Testing

The fix can be tested with:

```bash
python tools/dataset/convert_dataset_with_processors.py \
    --source-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled_filtered_static \
    --output-path /home/ljw/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled_filtered_static_dimen \
    --repo-id tianqirobotic/Pick_Water_V1_Labled_filtered_static_dimen \
    --config /home/ljw/projects/lerobotpiper/tools/dataset/configs/multi_step_example.py
```

With config containing:
```python
DimensionSelectorProcessorStep(
    targets={
        "action": {"start_dim": 8, "end_dim": None},
        "observation.state": [
            {"start_dim": 0, "end_dim": 7},
            {"start_dim": 14, "end_dim": 21}
        ],
    }
)
```

## Files Modified

- `tools/dataset/convert_dataset_with_processors.py` - Fixed `_fix_names_for_dimension_selectors` function

## Related

- See `docs/plans/2026-02-04-dimension-selector-multi-range-design.md` for the original multi-range feature implementation
