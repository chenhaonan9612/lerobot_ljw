# Gamepad Robot Control System - Technical Documentation

## 1. System Overview

This document describes the implementation of a gamepad-controlled robot system using ROS2 for data transmission and LeRobot framework for data recording. The system enables teleoperation of a Piper robotic arm through gamepad input, with comprehensive data logging for both actions and observations.

## 2. System Architecture

```
┌─────────────┐
│   Gamepad   │
│  (Input)    │
└──────┬──────┘
       │ Raw Input (buttons, joysticks)
       ▼
┌─────────────────────────┐
│  GamepadTeleop          │
│  - Read gamepad state   │
│  - Map to robot actions │
└──────┬──────────────────┘
       │ RobotAction (delta commands)
       ▼
┌─────────────────────────────────┐
│  Teleop Action Processor        │
│  Pipeline:                      │
│  1. DeltaBoundsAndSafety       │
│  2. EEDeltaToAbsolute          │
│  3. InverseKinematicsEEToJoints│
└──────┬──────────────────────────┘
       │ RobotAction (absolute joint positions)
       ▼
┌─────────────────────────┐
│  Robot Action Processor │
│  (Identity/Clipping)    │
└──────┬──────────────────┘
       │ Final Action Commands
       ▼
┌─────────────────────────┐
│  PiperFollower Robot    │
│  - Execute commands     │
│  - Read sensors         │
└──────┬──────────────────┘
       │ RobotObservation (joint states)
       ▼
┌─────────────────────────────────┐
│  Robot Observation Processor    │
│  Pipeline:                      │
│  1. ForwardKinematicsJointsToEE│
└──────┬──────────────────────────┘
       │ RobotObservation (EE pose + joints)
       ▼
┌─────────────────────────┐
│  LeRobotDataset         │
│  - Record actions       │
│  - Record observations  │
│  - Save to disk         │
└─────────────────────────┘
```

## 3. Data Flow Description

### 3.1 Gamepad Input Stage

**Component**: `GamepadTeleop` (from `lerobot.teleoperators.gamepad`)

**Input**: Raw gamepad hardware state
- Joystick axes (analog values)
- Button states (pressed/released)
- Trigger values

**Output**: `RobotAction` dictionary containing delta commands
- `target_x`, `target_y`, `target_z`: Translation deltas
- `target_wx`, `target_wy`, `target_wz`: Rotation deltas (axis-angle)
- `gripper_vel`: Gripper velocity command
- `enabled`: Boolean flag indicating if control is active

**Configuration** (from `examples/gamepad_to_piper/teleoperate.py:64-68`):
```python
GamepadTeleopConfig(
    use_gripper=True,
    control_mode="pose",  # or "joint"
    gamepad_type="piper"
)
```

### 3.2 Teleop Action Processing Pipeline

**Component**: `RobotProcessorPipeline` with multiple processing steps

#### Step 1: DeltaBoundsAndSafety
**Purpose**: Limit the magnitude of delta commands for safety

**Input**: Raw delta commands from gamepad
**Output**: Bounded delta commands

**Parameters** (from `examples/gamepad_to_piper/teleoperate.py:109-113`):
- `max_translation_delta`: 0.01 (meters)
- `max_rotation_delta`: 4 (degrees)
- `max_gripper_delta`: 0.25

**Functionality**:
- Clips translation deltas to prevent large jumps
- Clips rotation deltas to prevent sudden orientation changes
- Ensures smooth, safe motion

#### Step 2: EEDeltaToAbsolute
**Purpose**: Convert relative delta commands to absolute end-effector pose

**Input**: Bounded delta commands + current robot observation
**Output**: Absolute end-effector pose (position + orientation)

**Key Features** (from `src/lerobot/robots/so100_follower/robot_kinematic_processor.py:36-154`):
- Uses forward kinematics to get current EE pose from joint positions
- Applies delta translation to reference position
- Applies delta rotation to reference orientation
- Supports two modes:
  - `use_latched_reference=True`: Reference pose is fixed when control is enabled
  - `use_latched_reference=False`: Reference updates continuously (used in this system)

**Output Fields**:
- `ee.x`, `ee.y`, `ee.z`: Absolute position (meters)
- `ee.wx`, `ee.wy`, `ee.wz`: Absolute orientation as rotation vector (radians)
- `ee.gripper_vel`: Gripper velocity

#### Step 3: InverseKinematicsEEToJoints
**Purpose**: Convert absolute end-effector pose to joint positions

**Input**: Absolute EE pose
**Output**: Absolute joint positions for all motors

**Functionality** (from `src/lerobot/robots/so100_follower/robot_kinematic_processor.py:251-338`):
- Uses inverse kinematics solver (IK) to compute joint angles
- Takes current joint positions as initial guess for IK
- Converts `ee.gripper_vel` to `gripper.pos` using velocity integration

**Output Fields**:
- `joint1.pos`, `joint2.pos`, ..., `joint6.pos`: Joint positions (degrees)
- `gripper.pos`: Gripper position (0-100)

### 3.3 Robot Action Processing

**Component**: `robot_action_processor` (typically identity processor)

**Purpose**: Final processing before sending to robot (e.g., clipping to joint limits)

**Input**: Absolute joint positions
**Output**: Final action commands to send to robot

### 3.4 Robot Execution and Observation

**Component**: `PiperFollower` robot

**Execution** (from `src/lerobot/scripts/lerobot_record.py:369`):
```python
_sent_action = robot.send_action(robot_action_to_send)
```

**Observation** (from `src/lerobot/scripts/lerobot_record.py:309`):
```python
obs = robot.get_observation()
```

**Observation Contents**:
- Joint positions: `joint1.pos`, `joint2.pos`, ..., `joint6.pos`
- Gripper position: `gripper.pos`
- Camera images: `observation.images.front`, `observation.images.wrist`
- Timestamps

### 3.5 Robot Observation Processing Pipeline

**Component**: `robot_observation_processor` with forward kinematics

#### ForwardKinematicsJointsToEE
**Purpose**: Compute end-effector pose from joint positions

**Input**: Joint positions from robot sensors
**Output**: Joint positions + end-effector pose

**Functionality** (from `src/lerobot/robots/so100_follower/robot_kinematic_processor.py:425-456`):
- Uses forward kinematics to compute EE pose
- Adds EE pose to observation dictionary

**Output Fields Added**:
- `ee.x`, `ee.y`, `ee.z`: End-effector position (meters)
- `ee.wx`, `ee.wy`, `ee.wz`: End-effector orientation as rotation vector (radians)
- `ee.gripper_pos`: Gripper position

### 3.6 Data Recording

**Component**: `LeRobotDataset`

**Recording Logic** (from `src/lerobot/scripts/lerobot_record.py:372-375`):
```python
if dataset is not None:
    action_frame = build_dataset_frame(dataset.features, action_values, prefix=ACTION)
    observation_frame = build_dataset_frame(dataset.features, obs_processed, prefix=OBS_STR)
    frame = {**observation_frame, **action_frame, "task": single_task}
    dataset.add_frame(frame)
```

**Recorded Data Structure**:

**Actions** (what the system commanded):
- `action.ee.x`, `action.ee.y`, `action.ee.z`: Absolute end-effector position commands
- `action.ee.wx`, `action.ee.wy`, `action.ee.wz`: Absolute end-effector orientation commands
- `action.ee.gripper_pos`: Absolute gripper position command

**Observations** (what the robot actually did):
- `observation.state.ee.x`, `observation.state.ee.y`, `observation.state.ee.z`: Actual end-effector position
- `observation.state.ee.wx`, `observation.state.ee.wy`, `observation.state.ee.wz`: Actual end-effector orientation
- `observation.state.ee.gripper_pos`: Actual gripper position
- `observation.images.front`: Front camera image
- `observation.images.wrist`: Wrist camera image

**Note**: The system records absolute end-effector poses (both commands and observations), not joint positions, due to the `ForwardKinematicsJointsToEE` processor in the observation pipeline.

## 4. ROS2 Integration (Optional)

The system can optionally publish data to ROS2 topics for monitoring and debugging.

### 4.1 ROS2 Topics (from `teleoperate_test.py`)

**Published Topics**:
- `/right_arm/teleoperate_pose` (PoseStamped): Target end-effector pose

**Subscribed Topics** (for logging):
- `/right_arm/teleoperation/cur_joint_states` (JointState): Current joint positions
- `/right_arm/teleoperation/control_joint_states` (JointState): Commanded joint positions
- `/right_arm/teleoperation/cur_pose` (PoseStamped): Current end-effector pose
- `/right_arm/teleoperation/control_pose` (PoseStamped): Commanded end-effector pose

### 4.2 ROS2 Message Types

**PoseStamped**:
```
header:
  stamp: {sec, nanosec}
  frame_id: "base_link"
pose:
  position: {x, y, z}
  orientation: {x, y, z, w}  # Quaternion
```

**JointState**:
```
header:
  stamp: {sec, nanosec}
position: [joint1, joint2, ..., joint6, gripper]
```

## 5. Control Modes

The system supports two control modes:

### 5.1 Pose Control Mode (Default)
- Gamepad controls end-effector position and orientation
- Pipeline: Delta → Absolute EE Pose → IK → Joint Positions
- More intuitive for operators
- Used in the current configuration

### 5.2 Joint Control Mode
- Gamepad directly controls joint positions
- Pipeline: Delta → Absolute Joint Positions
- More direct control
- Faster computation (no IK required)

## 6. Key Components and Their Responsibilities

### 6.1 Kinematics Solver
**Class**: `PiperKinematics`
**File**: `lerobot/model/piper_kinematics.py`

**Responsibilities**:
- Forward kinematics: Joint positions → End-effector pose
- Inverse kinematics: End-effector pose → Joint positions
- Uses URDF model for robot geometry

### 6.2 Processor Pipelines
**Concept**: Chain of processing steps that transform data

**Types**:
1. **Teleop Action Processor**: Transforms gamepad input to robot commands
2. **Robot Action Processor**: Final processing before robot execution
3. **Robot Observation Processor**: Transforms raw sensor data to dataset format

**Benefits**:
- Modular design
- Easy to add/remove processing steps
- Consistent data transformation

### 6.3 Safety Mechanisms

**Delta Bounds** (from `DeltaBoundsAndSafety`):
- Limits maximum change per control cycle
- Prevents sudden, dangerous movements

**EE Bounds** (from `EEBoundsAndSafety`):
- Clips end-effector position to workspace limits
- Prevents collisions with workspace boundaries

**Joint Limits** (from `JointDeltaToAbsolute`):
- Ensures joint positions stay within mechanical limits
- Prevents damage to robot hardware

## 7. Data Recording Specifications

### 7.1 Dataset Structure

**Format**: HuggingFace Dataset (Parquet files + videos)

**Features**:
- Actions: Absolute end-effector commands
- Observations: Actual end-effector poses + camera images
- Task description: Text string describing the task

### 7.2 Recording Parameters

**From** `DatasetRecordConfig` (in `lerobot_record.py:134-176`):
- `fps`: 30 Hz (default)
- `episode_time_s`: 60 seconds per episode
- `reset_time_s`: 60 seconds for manual reset
- `num_episodes`: Number of episodes to record
- `video`: True (encode images as video)
- `push_to_hub`: Upload to HuggingFace Hub

### 7.3 Recorded Data Fields

**Action Fields** (absolute commands):
```python
{
    "action.ee.x": float,      # meters
    "action.ee.y": float,      # meters
    "action.ee.z": float,      # meters
    "action.ee.wx": float,     # radians (rotation vector)
    "action.ee.wy": float,     # radians
    "action.ee.wz": float,     # radians
    "action.ee.gripper_pos": float,  # 0-100
}
```

**Observation Fields** (actual state):
```python
{
    "observation.state.ee.x": float,
    "observation.state.ee.y": float,
    "observation.state.ee.z": float,
    "observation.state.ee.wx": float,
    "observation.state.ee.wy": float,
    "observation.state.ee.wz": float,
    "observation.state.ee.gripper_pos": float,
    "observation.images.front": np.ndarray,  # (H, W, 3)
    "observation.images.wrist": np.ndarray,  # (H, W, 3)
}
```

## 8. Implementation Requirements

### 8.1 Hardware Requirements
- Piper robotic arm with CAN bus interface
- Gamepad controller (compatible with pygame/inputs library)
- Front camera (USB/OpenCV compatible)
- Wrist camera (RealSense D435)

### 8.2 Software Requirements
- Python 3.8+
- LeRobot framework
- ROS2 (optional, for monitoring)
- PyKDL or similar for kinematics
- OpenCV for camera capture
- HuggingFace datasets library

### 8.3 Configuration Files
- Robot URDF: `asset/urdf/piper/piper.urdf`
- Motor specifications: `lerobot/motors/piper.py`
- Camera configurations: In robot config

## 9. Control Loop Timing

**Target Frequency**: 30 Hz (33.3 ms per cycle)

**Loop Breakdown** (from `lerobot_record.py:301-382`):
1. Get robot observation (~5 ms)
2. Process observation (~2 ms)
3. Get gamepad action (~1 ms)
4. Process action pipeline (~10 ms)
   - Delta bounds check
   - EE delta to absolute
   - Inverse kinematics
5. Send action to robot (~5 ms)
6. Record to dataset (~5 ms)
7. Sleep to maintain 30 Hz (~5 ms)

**Critical Path**: Inverse kinematics computation is typically the slowest step.

## 10. Error Handling and Recovery

### 10.1 IK Solver Failures
- If IK fails to find solution, keep previous command
- Log warning but continue operation
- Operator can release control and re-engage

### 10.2 Safety Violations
- If delta exceeds bounds, clip to maximum
- If EE pose exceeds workspace, clip to boundary
- If joint limits violated, clip to limits

### 10.3 Connection Failures
- Robot disconnection: Stop recording, attempt reconnection
- Gamepad disconnection: Hold last safe position
- Camera failure: Continue recording without images

## 11. Usage Example

```bash
# Start teleoperation with recording
python examples/gamepad_to_piper/teleoperate.py

# Or use lerobot-record command
lerobot-record \
    --robot.type=piper_follower \
    --robot.port=can0 \
    --robot.cameras='{
        "front": {"type": "opencv", "index_or_path": "/dev/video8"},
        "wrist": {"type": "realsense", "serial_number_or_name": "418222063022"}
    }' \
    --teleop.type=gamepad \
    --teleop.control_mode=pose \
    --dataset.repo_id=username/dataset_name \
    --dataset.num_episodes=50 \
    --dataset.fps=30
```

## 12. Summary

This system implements a complete pipeline for gamepad-controlled robot teleoperation with data recording:

1. **Gamepad** provides intuitive human input
2. **Processing pipeline** converts input to safe robot commands
3. **Kinematics** enables Cartesian space control
4. **Robot** executes commands and provides feedback
5. **Recording** captures both commands and observations for learning
6. **ROS2** (optional) provides monitoring and debugging capabilities

The key innovation is the processor pipeline architecture, which allows modular transformation of data while maintaining safety and recording absolute end-effector poses for downstream learning tasks.
