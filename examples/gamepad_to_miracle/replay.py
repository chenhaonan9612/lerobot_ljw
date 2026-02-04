#!/usr/bin/env python

"""
Replay a recorded episode on the MiracleRobot via ROS2 Service.

This script replays an episode from a dataset, sending the recorded
actions to the robot via ROS2.
Supports both pose and joint control modes.

Usage:
    # Single episode
    python replay.py --repo-id <repo_id> --episode-idx 0 --control-mode pose

    # Multiple episodes
    python replay.py --repo-id <repo_id> --episode-idx 0 1 2 --control-mode pose

    # Episode range
    python replay.py --repo-id <repo_id> --episode-range 0-5 --control-mode pose

    # Loop continuously
    python replay.py --repo-id <repo_id> --episode-range 0-5 --loop

    # With hand joint mode
    python replay.py --repo-id <repo_id> --episode-idx 0 --control-mode pose --hand-mode hand_joint
"""

import argparse
import logging
import time

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.robots.miracle_robot_ros2.config_miracle_robot_ros2 import MiracleRobotROS2Config
from lerobot.robots.miracle_robot_ros2.miracle_robot_ros2 import MiracleRobotROS2, get_joint_names
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import log_say
from lerobot.motors.miracle import MIRACLE_SPECS, get_hand_joint_names

# Default configuration
HF_REPO_ID = "tianqirobotic/Pick_Water_Miracle_filter_static_v1"
DATA_DIR = "/home/niic/lijiawei/lerobotpiper/data_miracle/"


def main():
    parser = argparse.ArgumentParser(description="Replay episode on MiracleRobot")
    parser.add_argument("--arm", type=str, default="right_arm", help="Arm namespace")
    parser.add_argument("--control-mode", type=str, default="joint", choices=["joint", "pose"],
                        help="Control mode: joint or pose")
    parser.add_argument("--hand-mode", type=str, default="hand_joint", choices=["hand_state", "hand_joint"],
                        help="Hand control mode: hand_state (grasp type 1-6) or hand_joint (7 joint angles from observation.state[15:22])")
    parser.add_argument("--repo-id", type=str, default=HF_REPO_ID, help="Dataset repository ID")
    parser.add_argument("--data-dir", type=str, default=DATA_DIR, help="Local data directory")
    parser.add_argument("--episode-idx", type=int, nargs='+', default=[0],
                        help="Episode index(es) to replay. Can be single value, multiple values, or range like '0 1 2' or use --episode-range")
    parser.add_argument("--episode-range", type=str, default=None,
                        help="Episode range to replay, e.g., '0-5' replays episodes 0,1,2,3,4,5")
    parser.add_argument("--loop", action="store_true", help="Loop replay continuously")
    args = parser.parse_args()

    # Parse episode indices
    episode_indices = []
    if args.episode_range:
        start, end = map(int, args.episode_range.split('-'))
        episode_indices = list(range(start, end + 1))
    else:
        episode_indices = args.episode_idx

    logging.basicConfig(level=logging.INFO)
    logging.info("Replay script starting...")

    # Create robot configuration
    robot_config = MiracleRobotROS2Config(
        arm_namespace=args.arm,
        use_both_arms=False,
        control_mode=args.control_mode,
        cameras={},
    )

    # Initialize robot
    robot = MiracleRobotROS2(robot_config)

    # Connect to the robot
    robot.connect()

    if not robot.is_connected:
        raise ValueError("Robot is not connected!")

    arm = args.arm
    motor_names = get_joint_names(arm)
    hand_joint_names = get_hand_joint_names(arm)

    dataset_path = f"{args.data_dir}{args.repo_id}"
    logging.info(f"Loading dataset from {dataset_path}")
    logging.info(f"Episodes to replay: {episode_indices}")

    try:
        while True:
            for episode_idx in episode_indices:
                logging.info(f"Loading episode {episode_idx}...")
                dataset = LeRobotDataset(args.repo_id, root=dataset_path, episodes=[episode_idx],video_backend="pyav")

                # Filter dataset to only include frames from the specified episode
                episode_frames = dataset.hf_dataset.filter(lambda x, ep=episode_idx: x["episode_index"] == ep)
                actions = episode_frames.select_columns(ACTION)

                # Extract observation.state for hand_joint mode
                obs_states = None
                if args.hand_mode == "hand_joint":
                    if OBS_STATE in episode_frames.column_names:
                        obs_states = episode_frames.select_columns(OBS_STATE)
                        logging.info(f"Using hand_joint mode with observation.state[15:22]")
                    else:
                        logging.warning(f"observation.state not found in dataset, falling back to hand_state mode")

                logging.info(f"Starting replay of episode {episode_idx}...")
                log_say(f"Replaying episode {episode_idx} in {args.control_mode} mode, hand_mode={args.hand_mode}")

                for idx in range(len(episode_frames)):
                    t0 = time.perf_counter()

                    # Get recorded action from dataset
                    action_names = dataset.features[ACTION]["names"]
                    recorded_action = {
                        name: float(actions[idx][ACTION][i]) for i, name in enumerate(action_names)
                    }

                    if args.control_mode == "pose":
                        # Check for EE pose with arm prefix
                        ee_keys = [
                            f"{arm}_ee_pos.x", f"{arm}_ee_pos.y", f"{arm}_ee_pos.z",
                            f"{arm}_ee_quat.x", f"{arm}_ee_quat.y", f"{arm}_ee_quat.z", f"{arm}_ee_quat.w"
                        ]
                        has_ee_pose = all(k in recorded_action for k in ee_keys)

                        if has_ee_pose:
                            # Send EE pose directly to ROS2
                            pose_action = {k: recorded_action[k] for k in ee_keys}

                            # Add hand control based on hand_mode
                            if args.hand_mode == "hand_joint" and obs_states is not None:
                                # Extract hand_joint from observation.state[15:22]
                                obs_state = obs_states[idx][OBS_STATE]
                                hand_joint_values = obs_state[15:22]
                                for i, name in enumerate(hand_joint_names):
                                    pose_action[name] = float(hand_joint_values[i])
                            else:
                                # Use hand_state (grasp type 1-6)
                                hand_state_key = f"{arm}_hand_state"
                                if hand_state_key in recorded_action:
                                    pose_action[hand_state_key] = recorded_action[hand_state_key]

                            robot.send_action(pose_action)
                        else:
                            logging.warning(f"Frame {idx}: Missing EE pose keys with arm prefix '{arm}_'")
                    else:
                        # Joint mode: send joint positions directly
                        joint_keys = [f"{name}.pos" for name in motor_names]
                        has_joints = all(k in recorded_action for k in joint_keys)

                        if has_joints:
                            joint_action = {k: recorded_action[k] for k in joint_keys}
                            # Add hand control based on hand_mode
                            if args.hand_mode == "hand_joint" and obs_states is not None:
                                # Extract hand_joint from observation.state[15:22]
                                obs_state = obs_states[idx][OBS_STATE]
                                hand_joint_values = obs_state[15:22]
                                for i, name in enumerate(hand_joint_names):
                                    joint_action[name] = float(hand_joint_values[i])
                            else:
                                # Use hand_state (grasp type 1-6)
                                hand_state_key = f"{arm}_hand_state"
                                if hand_state_key in recorded_action:
                                    joint_action[hand_state_key] = recorded_action[hand_state_key]
                            robot.send_action(joint_action)
                        else:
                            logging.warning(f"Frame {idx}: Missing joint position keys")

                    # Maintain timing
                    sleep_time = 1.0 / dataset.fps - (time.perf_counter() - t0)
                    if sleep_time > 0:
                        precise_sleep(sleep_time)

                log_say(f"Episode {episode_idx} complete")

            if not args.loop:
                break
            logging.info("Looping - restarting from first episode...")

    except KeyboardInterrupt:
        logging.info("Replay interrupted by user")

    # Cleanup
    log_say("Replay complete")
    robot.disconnect()


if __name__ == "__main__":
    main()
