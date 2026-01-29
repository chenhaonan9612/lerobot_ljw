"""
Example configuration for dimension selection and relative action conversion.

This config demonstrates how to use DimensionSelectorProcessorStep and
AbsoluteToRelativeActionProcessorStep to transform dataset features.

The conversion script processes data frame-by-frame:
1. DimensionSelectorProcessorStep selects specific dimensions from features
2. AbsoluteToRelativeActionProcessorStep converts absolute actions to relative
   (action - current observation.state)

Note: Action chunk handling (fetching multiple future actions) happens during
training via the dataset's __getitem__ method, not during dataset conversion.
The processor pipeline correctly handles action chunks when they are present
in the data during training.
"""

from lerobot.processor import (
    DimensionSelectorProcessorStep,
    AbsoluteToRelativeActionProcessorStep,
)

# Processor pipeline
PROCESSORS = [
    # Select specific dimensions from features
    DimensionSelectorProcessorStep(
        selections={
            "action": slice(7, None),  # Last 7 dimensions
            "observation.state": slice(None, 7),  # First 7 dimensions
        }
    ),
    # Convert absolute actions to relative (delta from current state)
    AbsoluteToRelativeActionProcessorStep(),
]

# Optional: Modify feature metadata
FEATURE_MODIFICATIONS = {}

# Optional: Remove features from output
FEATURES_TO_REMOVE = []
