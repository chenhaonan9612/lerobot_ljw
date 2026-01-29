"""
Example configuration for dimension selection.

This config selects specific dimensions from action and observation.state features.
Similar to the original convert_dataset_dimension.py but using the generic converter.

Usage:
    python examples/dataset/convert_dataset_with_processors.py \
        --source-path /path/to/source/dataset \
        --output-path /path/to/output/dataset \
        --repo-id user/new_dataset_name \
        --config examples/dataset/configs/dimension_select_example.py
"""

from lerobot.processor import DimensionSelectorProcessorStep

# Required: List of processor step instances
PROCESSORS = [
    DimensionSelectorProcessorStep(
        targets={
            "action": {"start_dim": 7, "end_dim": None},  # Select from dim 7 to end
            "observation.state": {"start_dim": 0, "end_dim": 7},  # Select first 7 dims
        }
    ),
]

# Optional: Features to remove from the output dataset
FEATURES_TO_REMOVE = []

# Optional: Additional feature modifications
FEATURE_MODIFICATIONS = {}
