"""
Example configuration for multi-step pipeline.

This config demonstrates chaining multiple processors:
1. Rename observations
2. Select dimensions
3. Remove unwanted features

Usage:
    python examples/dataset/convert_dataset_with_processors.py \
        --source-path /path/to/source/dataset \
        --output-path /path/to/output/dataset \
        --repo-id user/new_dataset_name \
        --config examples/dataset/configs/multi_step_example.py
"""

from lerobot.processor import (
    DimensionSelectorProcessorStep,
    RenameObservationsProcessorStep,
    AbsoluteToRelativeActionProcessorStep,
)


# Required: List of processor step instances (executed in order)
PROCESSORS = [
    # Step 1: Rename observation keys
    # RenameObservationsProcessorStep(
    #     rename_map={
    #         # "observation.old_name": "observation.new_name",
    #     }
    # ),
    # Step 2: Select specific dimensions
    # Single range example:
    # DimensionSelectorProcessorStep(
    #     targets={
    #         "action": {"start_dim": 8, "end_dim": None},
    #         "observation.state": {"start_dim": 0, "end_dim": 7},
    #     }
    # ),
    # Multiple ranges example (concatenates dimensions 0-7 and 14-21):
    
    #已经成功转换的数据集/home/ljw/VLA_DATA/tianqirobotic/Pick_Water_Miracle_filter_static_v1_dimen
    # DimensionSelectorProcessorStep(
    #     targets={
    #         "action": {"start_dim": 8, "end_dim": None},
    #         "observation.state": [
    #             {"start_dim": 0, "end_dim": 7},
    #             {"start_dim": 14, "end_dim": 21}
    #         ],
    #     }
    # ),

    DimensionSelectorProcessorStep(
        targets={
            "action": [{"start_dim": 8, "end_dim": 15},{"start_dim": 7, "end_dim": 8}],
            "observation.state": [
                {"start_dim": 0, "end_dim": 7},
                {"start_dim": 21, "end_dim": 22}
            ],
        }
    ),


    # AbsoluteToRelativeActionProcessorStep()
]

# Optional: Features to remove from the output dataset
FEATURES_TO_REMOVE = [
    # "observation.unused_feature",
]

# Optional: Additional feature modifications
FEATURE_MODIFICATIONS = {}
