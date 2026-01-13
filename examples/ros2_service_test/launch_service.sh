#!/bin/bash
# Launch ROS2 Service for MiracleRobot testing
# Usage: ./launch_service.sh [arm_namespace]

ARM_NAMESPACE=${1:-right_arm}
ROS2_SETUP_PATH="/opt/ros/jazzy/setup.bash"

echo "Starting ROS2 Service Bridge for ${ARM_NAMESPACE}..."

# Source ROS2 environment
source ${ROS2_SETUP_PATH}

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BRIDGE_SCRIPT="${PROJECT_ROOT}/src/lerobot/motors/miracle/ros2_service_bridge.py"

# Launch bridge
python3 ${BRIDGE_SCRIPT} \
    --arm ${ARM_NAMESPACE} \
    --get-state-service "/${ARM_NAMESPACE}/get_robot_state" \
    --send-pose-service "/${ARM_NAMESPACE}/send_pose_command"
