#!/usr/bin/env python

"""
Compare task definitions between two datasets.

This script compares:
1. tasks.parquet files
2. task_index for each episode
3. Task-related metadata in info.json and stats.json
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def compare_tasks_parquet(path1: Path, path2: Path) -> dict:
    """Compare tasks.parquet files between two datasets."""
    tasks1_path = path1 / "meta" / "tasks.parquet"
    tasks2_path = path2 / "meta" / "tasks.parquet"

    if not tasks1_path.exists():
        return {"error": f"tasks.parquet not found in {path1}"}
    if not tasks2_path.exists():
        return {"error": f"tasks.parquet not found in {path2}"}

    tasks1 = pd.read_parquet(tasks1_path)
    tasks2 = pd.read_parquet(tasks2_path)

    result = {
        "identical": tasks1.equals(tasks2),
        "dataset1_tasks": tasks1.to_dict('records'),
        "dataset2_tasks": tasks2.to_dict('records'),
    }

    if not result["identical"]:
        result["differences"] = {
            "shape": (tasks1.shape, tasks2.shape),
            "columns": (list(tasks1.columns), list(tasks2.columns)),
        }

    return result


def compare_episode_tasks(dataset1: LeRobotDataset, dataset2: LeRobotDataset) -> dict:
    """Compare task_index for each episode between two datasets."""
    result = {
        "total_episodes": (dataset1.meta.total_episodes, dataset2.meta.total_episodes),
        "episode_comparisons": []
    }

    min_episodes = min(dataset1.meta.total_episodes, dataset2.meta.total_episodes)

    for ep_idx in range(min_episodes):
        ep1_info = dataset1.meta.episodes[ep_idx]
        ep2_info = dataset2.meta.episodes[ep_idx]

        # Get first frame of each episode to check task_index
        frame1 = dataset1[ep1_info["dataset_from_index"]]
        frame2 = dataset2[ep2_info["dataset_from_index"]]

        task_idx1 = frame1.get("task_index", None)
        task_idx2 = frame2.get("task_index", None)

        if hasattr(task_idx1, 'item'):
            task_idx1 = task_idx1.item()
        if hasattr(task_idx2, 'item'):
            task_idx2 = task_idx2.item()

        # Get task names
        task1 = dataset1.meta.tasks.index[task_idx1] if dataset1.meta.tasks is not None else None
        task2 = dataset2.meta.tasks.index[task_idx2] if dataset2.meta.tasks is not None else None

        ep_comparison = {
            "episode_index": ep_idx,
            "task_index": (task_idx1, task_idx2),
            "task_name": (task1, task2),
            "identical": task_idx1 == task_idx2,
            "episode_length": (ep1_info["dataset_to_index"] - ep1_info["dataset_from_index"],
                             ep2_info["dataset_to_index"] - ep2_info["dataset_from_index"])
        }

        result["episode_comparisons"].append(ep_comparison)

    # Count mismatches
    mismatches = [ep for ep in result["episode_comparisons"] if not ep["identical"]]
    result["total_mismatches"] = len(mismatches)
    result["mismatch_episodes"] = mismatches

    return result


def compare_task_stats(path1: Path, path2: Path) -> dict:
    """Compare task-related statistics in stats.json."""
    stats1_path = path1 / "meta" / "stats.json"
    stats2_path = path2 / "meta" / "stats.json"

    if not stats1_path.exists() or not stats2_path.exists():
        return {"error": "stats.json not found in one or both datasets"}

    with open(stats1_path) as f:
        stats1 = json.load(f)
    with open(stats2_path) as f:
        stats2 = json.load(f)

    # Extract task_index related stats
    task_stats1 = {k: v for k, v in stats1.items() if "task_index" in k}
    task_stats2 = {k: v for k, v in stats2.items() if "task_index" in k}

    return {
        "dataset1_task_stats": task_stats1,
        "dataset2_task_stats": task_stats2,
        "identical": task_stats1 == task_stats2
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare task definitions between two datasets"
    )
    parser.add_argument(
        "--dataset1",
        type=str,
        required=True,
        help="Path to first dataset"
    )
    parser.add_argument(
        "--dataset2",
        type=str,
        required=True,
        help="Path to second dataset"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file for comparison results"
    )

    args = parser.parse_args()

    path1 = Path(args.dataset1)
    path2 = Path(args.dataset2)

    print(f"Comparing datasets:")
    print(f"  Dataset 1: {path1}")
    print(f"  Dataset 2: {path2}")
    print()

    # Load datasets
    print("Loading datasets...")
    dataset1 = LeRobotDataset(repo_id=path1.name, root=path1)
    dataset2 = LeRobotDataset(repo_id=path2.name, root=path2)
    print(f"  Dataset 1: {dataset1.meta.total_episodes} episodes, {dataset1.meta.total_frames} frames")
    print(f"  Dataset 2: {dataset2.meta.total_episodes} episodes, {dataset2.meta.total_frames} frames")
    print()

    # Compare tasks.parquet
    print("Comparing tasks.parquet files...")
    tasks_comparison = compare_tasks_parquet(path1, path2)
    if "error" in tasks_comparison:
        print(f"  ERROR: {tasks_comparison['error']}")
    else:
        print(f"  Tasks identical: {tasks_comparison['identical']}")
        if tasks_comparison['identical']:
            print(f"  ✓ Both datasets have the same task definitions")
            print(f"  Tasks: {tasks_comparison['dataset1_tasks']}")
        else:
            print(f"  ✗ Task definitions differ!")
            print(f"  Dataset 1 tasks: {tasks_comparison['dataset1_tasks']}")
            print(f"  Dataset 2 tasks: {tasks_comparison['dataset2_tasks']}")
    print()

    # Compare episode tasks
    print("Comparing task_index for each episode...")
    episode_comparison = compare_episode_tasks(dataset1, dataset2)
    print(f"  Total episodes compared: {min(episode_comparison['total_episodes'])}")
    print(f"  Mismatches: {episode_comparison['total_mismatches']}")

    if episode_comparison['total_mismatches'] > 0:
        print(f"  ✗ Found {episode_comparison['total_mismatches']} episodes with different task assignments!")
        print("\n  Mismatched episodes:")
        for ep in episode_comparison['mismatch_episodes'][:10]:  # Show first 10
            print(f"    Episode {ep['episode_index']}: task_index {ep['task_index'][0]} vs {ep['task_index'][1]}")
            print(f"      Task names: '{ep['task_name'][0]}' vs '{ep['task_name'][1]}'")
            print(f"      Episode lengths: {ep['episode_length'][0]} vs {ep['episode_length'][1]}")
        if episode_comparison['total_mismatches'] > 10:
            print(f"    ... and {episode_comparison['total_mismatches'] - 10} more")
    else:
        print(f"  ✓ All episodes have identical task assignments")
    print()

    # Compare task stats
    print("Comparing task statistics in stats.json...")
    stats_comparison = compare_task_stats(path1, path2)
    if "error" in stats_comparison:
        print(f"  ERROR: {stats_comparison['error']}")
    else:
        print(f"  Task stats identical: {stats_comparison['identical']}")
        if not stats_comparison['identical']:
            print(f"  ✗ Task statistics differ!")
            print(f"  Dataset 1 task stats: {stats_comparison['dataset1_task_stats']}")
            print(f"  Dataset 2 task stats: {stats_comparison['dataset2_task_stats']}")
        else:
            print(f"  ✓ Task statistics are identical")
    print()

    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    all_identical = (
        tasks_comparison.get('identical', False) and
        episode_comparison['total_mismatches'] == 0 and
        stats_comparison.get('identical', False)
    )

    if all_identical:
        print("✓ All task definitions are IDENTICAL between the two datasets")
    else:
        print("✗ Task definitions DIFFER between the two datasets")
        print("\nDifferences found in:")
        if not tasks_comparison.get('identical', False):
            print("  - tasks.parquet file")
        if episode_comparison['total_mismatches'] > 0:
            print(f"  - Episode task assignments ({episode_comparison['total_mismatches']} episodes)")
        if not stats_comparison.get('identical', False):
            print("  - Task statistics in stats.json")

    # Save results if output specified
    if args.output:
        results = {
            "tasks_parquet": tasks_comparison,
            "episode_tasks": episode_comparison,
            "task_stats": stats_comparison,
            "summary": {
                "all_identical": all_identical
            }
        }
        output_path = Path(args.output)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nDetailed results saved to: {output_path}")


if __name__ == "__main__":
    main()
