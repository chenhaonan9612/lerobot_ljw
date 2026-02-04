# Merge Task Annotations Design

## Overview

This document describes the design for merging task annotations from a labeled LeRobot dataset to an unlabeled dataset.

## Problem Statement

We have two datasets:
- **Source (labeled)**: `Pick_Water_Miracle__filtered_20260203_2127` - Contains proper task names (e.g., "Pick a bottle of Sprite")
- **Target (unlabeled)**: `Pick_Water_Miracle_filter_static_v1` - Contains numeric task names (e.g., "3", "0", "1")

Both datasets have the same 511 episodes with one-to-one correspondence (episode 0 in source = episode 0 in target).

## Files to Modify

### 1. data/chunk-*/file-*.parquet
- Update `task_index` column for each frame based on the source dataset

### 2. meta/tasks.parquet
- Replace numeric task names with actual task names
- Update task_index mapping to match source dataset

### 3. meta/episodes/chunk-*/file-*.parquet
- Update `tasks` column from numeric arrays to task name arrays
- Update `stats/task_index/*` statistics (min, max, mean, std, count, q01, q10, q50, q90, q99)

### 4. meta/stats.json
- Update global `task_index` statistics

### 5. videos/ directory
- No changes needed (video files remain unchanged)

## Implementation

### Script: `tools/dataset/merge_task_annotations.py`

```
Usage:
    python tools/dataset/merge_task_annotations.py \
        --source-path /path/to/labeled/dataset \
        --target-path /path/to/unlabeled/dataset \
        [--dry-run]
```

### Algorithm

1. Load source dataset's task information:
   - Read `meta/tasks.parquet` to get task name -> task_index mapping
   - Read `meta/episodes/.../file-*.parquet` to get each episode's task list

2. Build episode -> task mapping from source dataset

3. Update target dataset:
   - Copy `meta/tasks.parquet` from source
   - Update `data/.../file-*.parquet` task_index column
   - Update `meta/episodes/.../file-*.parquet` tasks column and stats
   - Recalculate and update `meta/stats.json`

### Data Flow

```
Source Dataset                    Target Dataset
--------------                    --------------
meta/tasks.parquet    ------>     meta/tasks.parquet (copy)
meta/episodes/...     ------>     meta/episodes/... (update tasks, stats)
                      ------>     data/... (update task_index)
                      ------>     meta/stats.json (recalculate)
```

## Validation

After running the script, verify:
1. `meta/tasks.parquet` contains proper task names
2. `data/.../file-*.parquet` has correct task_index values
3. `meta/episodes/.../file-*.parquet` has correct tasks arrays
4. `meta/stats.json` has correct task_index statistics
