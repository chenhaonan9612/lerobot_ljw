#!/bin/bash
# Test record script for MiracleRobot
# Usage: ./test_record.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

cd ${PROJECT_ROOT}

# Run record script with test parameters
python examples/gamepad_to_miracle/record.py \
    --arm right_arm \
    --control-mode pose \
    --repo-id test/miracle_test \
    --data-dir ./data/test/ \
    --num-episodes 1 \
    --fps 30 \
    --episode-time-s 60
