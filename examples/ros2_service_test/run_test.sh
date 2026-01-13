#!/bin/bash
# Test the complete record.py flow with mock ROS2 services
# Usage: ./run_test.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

echo "=== MiracleRobot Record Test ==="
echo ""

# Check if ROS2 is available
if [ ! -f "/opt/ros/jazzy/setup.bash" ]; then
    echo "ERROR: ROS2 Jazzy not found at /opt/ros/jazzy/setup.bash"
    exit 1
fi

echo "Step 1: Starting mock ROS2 service server..."
source /opt/ros/jazzy/setup.bash

# Start mock service in background
python3 ${SCRIPT_DIR}/mock_robot_service.py --arm right_arm &
MOCK_PID=$!
echo "  Mock service PID: $MOCK_PID"

# Wait for service to start
sleep 2

# Verify service is running
if ! kill -0 $MOCK_PID 2>/dev/null; then
    echo "ERROR: Mock service failed to start"
    exit 1
fi

echo "  Mock service started successfully"
echo ""

echo "Step 2: Running record.py test..."
echo "  Press SPACE to start recording, then use gamepad to control"
echo "  Press ESC to stop recording"
echo ""

# Cleanup function
cleanup() {
    echo ""
    echo "Cleaning up..."
    kill $MOCK_PID 2>/dev/null || true
    echo "Done"
}
trap cleanup EXIT

# Run record.py with lerobot conda environment
cd ${PROJECT_ROOT}
/home/ljw/miniconda3/envs/lerobot/bin/python examples/gamepad_to_miracle/record.py \
    --arm right_arm \
    --control-mode pose \
    --repo-id test/miracle_record_test \
    --data-dir ./data/test/ \
    --num-episodes 1 \
    --fps 10 \
    --episode-time-s 30
