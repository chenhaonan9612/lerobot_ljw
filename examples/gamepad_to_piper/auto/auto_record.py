# !/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
from dataclasses import dataclass, field
import random
import re
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as R

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.pipeline_features import aggregate_pipeline_dataset_features, create_initial_features
from lerobot.datasets.utils import combine_feature_dicts
from lerobot.processor import RobotAction, RobotObservation, RobotProcessorPipeline, make_default_robot_action_processor
from lerobot.processor.converters import (
    observation_to_transition,
    robot_action_observation_to_transition,
    robot_action_observation_info_to_transition,
    transition_to_observation,
    transition_to_robot_action,
)
from lerobot.datasets.video_utils import VideoEncodingManager
from lerobot.robots.piper_follower.config_piper_follower import PiperRobotConfig
from lerobot.robots.piper_follower.piper_follower import PiperFollower
from lerobot.scripts.lerobot_record import record_loop
from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.model.piper_kinematics import PiperKinematics
from lerobot.processor.core import EnvTransition, TransitionKey
from lerobot.processor.pipeline import ProcessorStep
from lerobot.processor.piper_processor import (
    DeltaBoundsAndSafety,
    EEDeltaToAbsolute,
    ForwardKinematicsJointsToEE,
    InverseKinematicsEEToJoints,
    JointDeltaToAbsolute,
    JointDeltaToReverseObservationProcessorStep,
    RobotInfoProcessorStep,
    PoseDeltaToReverseObservationProcessorStep,
    PoseDeltaToReverseObservationLocalProcessorStep,
)
from lerobot.utils.control_utils import (
    init_keyboard_listener,
    sanity_check_dataset_name,
    sanity_check_dataset_robot_compatibility,
    is_headless,
)
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import log_say, init_logging
from lerobot.utils.visualization_utils import init_rerun
from lerobot.motors.piper import MOTOR_NAMES, PIPER_SPECS, MOTOR_NAMES_WITH_GRIPPER

NUM_EPISODES = 18
FPS = 30
EPISODE_TIME_SEC = 3600
RESET_TIME_SEC = 5
TASK_DESCRIPTION = "pick a bottle of water"
HF_REPO_ID = "tianqirobotics/Pick_Water1"
DATA_DIR = "/home/ljw/projects/lerobotpiper/asset/data/"
POINTS_PATH = "/home/ljw/projects/lerobotpiper/examples/gamepad_to_piper/auto/points.csv"
# 控制模式: "joint" 或 "pose"
CONTROL_MODE = "pose"  # 可以改为 "pose" 以使用位姿控制
resume=False

@dataclass(kw_only=True)
class AutoTeleopConfig(TeleoperatorConfig):
    pass


@dataclass
class AutoPhase:
    kind: str
    target_pose: dict[str, float] | None = None
    max_steps: int = 300


@dataclass
class AutoEpisodePlan:
    phases: list[AutoPhase]


class AutoTeleop(Teleoperator):
    config_class = AutoTeleopConfig
    name = "auto"

    def __init__(self, config: AutoTeleopConfig, *, fps: int, events: dict[str, Any] | None = None):
        super().__init__(config)
        self._fps = fps
        self._events = events
        self._connected = False
        self._plan: AutoEpisodePlan | None = None
        self._phase_idx = 0
        self._phase_step = 0
        self._target_reached = False
        self.go_home_triggered = False
        self._episode_done = False

    @property
    def action_features(self) -> dict:
        if CONTROL_MODE == "joint":
            return {
                "joint_1_delta": float,
                "joint_2_delta": float,
                "joint_3_delta": float,
                "joint_4_delta": float,
                "joint_5_delta": float,
                "joint_6_delta": float,
                "gripper_delta": float,
            }
        return {
            "x_delta": float,
            "y_delta": float,
            "z_delta": float,
            "roll_delta": float,
            "pitch_delta": float,
            "yaw_delta": float,
            "gripper_delta": float,
        }

    @property
    def feedback_features(self) -> dict:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    def connect(self, calibrate: bool = True) -> None:
        self._connected = True

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        return

    def configure(self) -> None:
        return

    def disconnect(self) -> None:
        self._connected = False

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        return

    def reset(self) -> None:
        self._plan = None
        self._phase_idx = 0
        self._phase_step = 0
        self._target_reached = False
        self.go_home_triggered = False
        self._episode_done = False

    def start_episode(self, plan: AutoEpisodePlan) -> None:
        self.reset()
        self._plan = plan

    def notify_target_reached(self) -> None:
        self._target_reached = True

    def get_action(self) -> dict[str, Any]:
        if CONTROL_MODE == "joint":
            return {
                "joint_1_delta": 0.0,
                "joint_2_delta": 0.0,
                "joint_3_delta": 0.0,
                "joint_4_delta": 0.0,
                "joint_5_delta": 0.0,
                "joint_6_delta": 0.0,
                "gripper_delta": 0.0,
            }
        return {
            "x_delta": 0.0,
            "y_delta": 0.0,
            "z_delta": 0.0,
            "roll_delta": 0.0,
            "pitch_delta": 0.0,
            "yaw_delta": 0.0,
            "gripper_delta": 0.0,
        }

    def get_info(self) -> dict[str, Any]:
        if self._episode_done:
            return {"movement_speed": 100, "go_home_triggered": False}

        if self._plan is None or self._phase_idx >= len(self._plan.phases):
            self._finish_episode()
            return {"movement_speed": 100, "go_home_triggered": False}

        phase = self._plan.phases[self._phase_idx]

        if phase.kind == "target":
            if self._target_reached or self._phase_step >= int(phase.max_steps):
                self._advance_phase()
                return self.get_info()
            self._phase_step += 1
            return {
                "movement_speed": 100,
                "go_home_triggered": False,
                "target_pose": dict(phase.target_pose or {}),
            }

        if phase.kind == "wait":
            if self._phase_step >= int(phase.max_steps):
                self._advance_phase()
                return self.get_info()
            self._phase_step += 1
            return {
                "movement_speed": 0,
                "go_home_triggered": False,
            }

        if phase.kind == "go_home":
            if self._phase_step == 0:
                self.go_home_triggered = True
            self._phase_step += 1
            if self._phase_step > 1 and not self.go_home_triggered:
                self._advance_phase()
                return self.get_info()
            return {
                "movement_speed": 100,
                "go_home_triggered": bool(self.go_home_triggered),
            }

        self._advance_phase()
        return self.get_info()

    def _advance_phase(self) -> None:
        self._phase_idx += 1
        self._phase_step = 0
        self._target_reached = False
        if self._plan is not None and self._phase_idx >= len(self._plan.phases):
            self._finish_episode()

    def _finish_episode(self) -> None:
        if self._episode_done:
            return
        self._episode_done = True
        if self._events is not None:
            self._events["exit_early"] = True


@dataclass
class AutoTargetPoseDeltaProcessorStep(ProcessorStep):
    teleop: Any = field(default=None, repr=False)
    max_translation_delta: float = 0.01
    max_rotation_delta: float = 4.0
    max_gripper_delta: float = 0.25
    position_tolerance: float = 0.005
    rotation_tolerance_deg: float = 2.0
    gripper_tolerance: float = 0.02
    settle_steps: int = 5
    _within_tol_steps: int = field(default=0, init=False, repr=False)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        new_transition = transition.copy()
        info = dict(new_transition.get(TransitionKey.INFO) or {})
        target = info.get("target_pose")
        action = new_transition.get(TransitionKey.ACTION)
        observation = new_transition.get(TransitionKey.OBSERVATION)

        if not isinstance(target, dict) or action is None or observation is None:
            self._within_tol_steps = 0
            return new_transition

        updated_action = self._process_action(action, observation, target)
        if self._is_at_goal(observation, target):
            if self.teleop is not None and hasattr(self.teleop, "notify_target_reached"):
                try:
                    self.teleop.notify_target_reached()
                except Exception:
                    pass
            updated_action = self._zero_deltas(updated_action)

        return EnvTransition(
            observation=new_transition.get(TransitionKey.OBSERVATION),
            action=updated_action,
            reward=new_transition.get(TransitionKey.REWARD),
            done=new_transition.get(TransitionKey.DONE),
            truncated=new_transition.get(TransitionKey.TRUNCATED),
            info=info,
            complementary_data=new_transition.get(TransitionKey.COMPLEMENTARY_DATA),
        )

    def reset(self) -> None:
        self._within_tol_steps = 0

    def transform_features(self, features):
        return features

    def _zero_deltas(self, action: RobotAction) -> RobotAction:
        if not isinstance(action, dict):
            return action
        updated_action = dict(action)
        for key in [
            "x_delta",
            "y_delta",
            "z_delta",
            "roll_delta",
            "pitch_delta",
            "yaw_delta",
            "gripper_delta",
        ]:
            if key in updated_action:
                updated_action[key] = 0.0
        return updated_action

    def _is_at_goal(self, observation: RobotObservation, target_pose: dict[str, Any]) -> bool:
        if not isinstance(observation, dict):
            self._within_tol_steps = 0
            return False

        required = [
            "ee.pos_x",
            "ee.pos_y",
            "ee.pos_z",
            "ee.quat_w",
            "ee.quat_x",
            "ee.quat_y",
            "ee.quat_z",
            # "ee.gripper",
        ]
        if any(k not in observation for k in required):
            self._within_tol_steps = 0
            return False

        target_xyz = np.array(
            [
                float(target_pose["x"]),
                float(target_pose["y"]),
                float(target_pose["z"]),
            ]
        )
        target_rpy = np.array(
            [
                float(target_pose["roll"]),
                float(target_pose["pitch"]),
                float(target_pose["yaw"]),
            ]
        )
        target_rot = R.from_euler("xyz", target_rpy, degrees=False)
        # target_gripper = float(target_pose["gripper"])

        current_xyz = np.array(
            [
                float(observation["ee.pos_x"]),
                float(observation["ee.pos_y"]),
                float(observation["ee.pos_z"]),
            ]
        )
        # current_gripper = float(observation["ee.gripper"])

        current_quat_xyzw = np.array(
            [
                float(observation["ee.quat_x"]),
                float(observation["ee.quat_y"]),
                float(observation["ee.quat_z"]),
                float(observation["ee.quat_w"]),
            ]
        )
        current_rot = R.from_quat(current_quat_xyzw)

        pos_err = float(np.linalg.norm(target_xyz - current_xyz))
        rot_err_local = current_rot.inv() * target_rot
        rot_err_deg = float(np.degrees(np.linalg.norm(rot_err_local.as_rotvec())))
        gripper_err: float | None = None
        if "ee.gripper" in observation and "gripper" in target_pose:
            try:
                target_gripper = float(target_pose["gripper"])
                current_gripper = float(observation["ee.gripper"])
                # Only enforce gripper tolerance when commanding an opening motion.
                # When grasping an object, the gripper may be physically unable to reach the
                # commanded closing target, which would otherwise prevent phase completion.
                if target_gripper >= current_gripper:
                    gripper_err = float(abs(target_gripper - current_gripper))
            except Exception:
                gripper_err = None

        within = pos_err <= self.position_tolerance and rot_err_deg <= self.rotation_tolerance_deg
        if gripper_err is not None:
            within = within and gripper_err <= self.gripper_tolerance
        if within:
            self._within_tol_steps += 1
        else:
            self._within_tol_steps = 0
        return self._within_tol_steps >= int(self.settle_steps)

    def _process_action(
        self, action: RobotAction, observation: RobotObservation, target_pose: dict[str, Any]
    ) -> RobotAction:
        if not isinstance(action, dict) or not isinstance(observation, dict):
            return action

        required = [
            "ee.pos_x",
            "ee.pos_y",
            "ee.pos_z",
            "ee.quat_w",
            "ee.quat_x",
            "ee.quat_y",
            "ee.quat_z",
            "ee.gripper",
        ]
        if any(k not in observation for k in required):
            return action

        target_xyz = np.array(
            [
                float(target_pose["x"]),
                float(target_pose["y"]),
                float(target_pose["z"]),
            ]
        )
        target_rpy = np.array(
            [
                float(target_pose["roll"]),
                float(target_pose["pitch"]),
                float(target_pose["yaw"]),
            ]
        )
        target_rot = R.from_euler("xyz", target_rpy, degrees=False)
        target_gripper = float(target_pose["gripper"])

        current_xyz = np.array(
            [
                float(observation["ee.pos_x"]),
                float(observation["ee.pos_y"]),
                float(observation["ee.pos_z"]),
            ]
        )
        current_gripper = float(observation["ee.gripper"])

        current_quat_xyzw = np.array(
            [
                float(observation["ee.quat_x"]),
                float(observation["ee.quat_y"]),
                float(observation["ee.quat_z"]),
                float(observation["ee.quat_w"]),
            ]
        )
        current_rot = R.from_quat(current_quat_xyzw)

        delta_xyz_world = target_xyz - current_xyz
        delta_xyz_local = current_rot.inv().apply(delta_xyz_world)
        delta_xyz_local = np.clip(delta_xyz_local, -self.max_translation_delta, self.max_translation_delta)

        rot_err_local = current_rot.inv() * target_rot
        try:
            delta_rpy_deg = rot_err_local.as_euler("xyz", degrees=True)
        except Exception:
            rotvec = rot_err_local.as_rotvec()
            max_rotvec = np.deg2rad(self.max_rotation_delta)
            rotvec_norm = float(np.linalg.norm(rotvec))
            if rotvec_norm > max_rotvec and rotvec_norm > 0.0:
                rotvec = rotvec * (max_rotvec / rotvec_norm)
            delta_rpy_deg = R.from_rotvec(rotvec).as_euler("xyz", degrees=True)
        delta_rpy_deg = np.clip(delta_rpy_deg, -self.max_rotation_delta, self.max_rotation_delta)

        delta_gripper = float(
            np.clip(target_gripper - current_gripper, -self.max_gripper_delta, self.max_gripper_delta)
        )

        updated_action = dict(action)
        updated_action.update(
            {
                "x_delta": float(delta_xyz_local[0]),
                "y_delta": float(delta_xyz_local[1]),
                "z_delta": float(delta_xyz_local[2]),
                "roll_delta": float(delta_rpy_deg[0]),
                "pitch_delta": float(delta_rpy_deg[1]),
                "yaw_delta": float(delta_rpy_deg[2]),
                "gripper_delta": delta_gripper,
            }
        )
        return updated_action


def _parse_numeric_csv_rows(path: str) -> list[list[float]]:
    rows: list[list[float]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                continue
            if re.search(r"[a-zA-Z]", stripped):
                continue
            parts = [p.strip() for p in stripped.split(",")]
            if len(parts) != 6:
                continue
            try:
                vals = [float(p) for p in parts]
            except Exception:
                continue
            rows.append(vals)
    return rows


def _load_base_poses(points_path: str) -> tuple[dict[str, float], dict[str, float]]:
    rows = _parse_numeric_csv_rows(points_path)
    if len(rows) < 2:
        raise ValueError(f"Need at least 2 numeric pose rows in {points_path}, got {len(rows)}")

    def to_pose(vals: list[float]) -> dict[str, float]:
        return {
            "x": float(vals[0]),
            "y": float(vals[1]),
            "z": float(vals[2]),
            "roll": float(vals[3]),
            "pitch": float(vals[4]),
            "yaw": float(vals[5]),
        }

    return to_pose(rows[0]), to_pose(rows[1])


def _make_target_pose(
    base: dict[str, float], *, x: float | None = None, y: float | None = None, z: float | None = None,
    roll: float | None = None, pitch: float | None = None, yaw: float | None = None, gripper: float = 0.6
) -> dict[str, float]:
    return {
        "x": float(base["x"] if x is None else x),
        "y": float(base["y"] if y is None else y),
        "z": float(base["z"] if z is None else z),
        "roll": float(base["roll"] if roll is None else roll),
        "pitch": float(base["pitch"] if pitch is None else pitch),
        "yaw": float(base["yaw"] if yaw is None else yaw),
        "gripper": float(gripper),
    }


def build_episode_plan(
    *,
    base_pose: dict[str, float],
    y_offset: float,
    fps: int,
) -> AutoEpisodePlan:
    approach_gripper = random.uniform(0.73, 0.76)
    approach = _make_target_pose(
        base_pose,
        y=base_pose["y"] + y_offset,
        z=base_pose["z"]+random.uniform(0.008,0.013),
        gripper=0,
    )
    open_gripper = _make_target_pose(
        base_pose,
        x=approach["x"],
        y=approach["y"],
        z=approach["z"],
        gripper=approach_gripper,
    )

    x_in = random.uniform(0.065,0.07)
    move_in = _make_target_pose(
        base_pose,
        x=base_pose["x"]+x_in,
        y=approach["y"],
        z=approach["z"]-random.uniform(0.008,0.017),
        gripper=open_gripper["gripper"],
    )
    close_gripper = _make_target_pose(
        base_pose,
        x=move_in["x"],
        y=move_in["y"],
        z=move_in["z"],
        gripper=random.uniform(0.0, 0.3),
    )

    lift_z = float(open_gripper["z"] + random.uniform(0.03, 0.043))
    lift = _make_target_pose(
        base_pose,
        x=move_in["x"],
        y=move_in["y"],
        z=lift_z,
        gripper=close_gripper["gripper"],
    )

    retract = _make_target_pose(
        base_pose,
        x=float(base_pose["x"]-random.uniform(0.04,0.08)),
        y=move_in["y"],
        z=lift_z,
        gripper=lift["gripper"],
    )

    return AutoEpisodePlan(
        phases=[
            AutoPhase(kind="target", target_pose=approach, max_steps=int(6 * fps)),
            AutoPhase(kind="target", target_pose=open_gripper, max_steps=int(6 * fps)),
            # AutoPhase(kind="wait", target_pose=None, max_steps=int(2 * fps)),
            AutoPhase(kind="target", target_pose=move_in, max_steps=int(6 * fps)),
            AutoPhase(kind="target", target_pose=close_gripper, max_steps=int(6 * fps)),
            AutoPhase(kind="target", target_pose=lift, max_steps=int(6 * fps)),
            AutoPhase(kind="target", target_pose=retract, max_steps=int(6 * fps)),
            AutoPhase(kind="go_home", target_pose=None, max_steps=int(20 * fps)),
        ]
    )


def main():
    init_logging()
    # Create the robot and teleoperator configurations
    camera_config = {
        "front": OpenCVCameraConfig(index_or_path="/dev/video8", width=640, height=480, fps=FPS),
        "wrist": RealSenseCameraConfig(serial_number_or_name="418222063022", width=640, height=480, fps=FPS)}
    robot_config = PiperRobotConfig(
        port="can0",
        cameras=camera_config,
        max_relative_target=100.0,  # 限制最大相对运动，暂时设置为100，不限制，DeltaBoundsAndSafety做了限制
    )

    # Initialize the robot and teleoperator
    robot = PiperFollower(robot_config)
    listener, events = init_keyboard_listener()
    auto_config = AutoTeleopConfig(id="auto")
    auto_teleop = AutoTeleop(auto_config, fps=FPS, events=events)

    # 运动学求解器
    kinematics_solver = PiperKinematics(
        urdf_path="./asset/urdf/piper/piper.urdf",
        target_link_name="link6",  # Piper 末端执行器连杆名称
    )

    # Build pipeline to convert Teleop action to robot action
    # 根据控制模式选择不同的处理器
    if CONTROL_MODE == "joint":
        # 关节模式：增量 -> 绝对关节角度
        gamepad_to_robot_joints_processor = RobotProcessorPipeline[
            tuple[RobotAction, RobotObservation], RobotAction
        ](
            steps=[
                DeltaBoundsAndSafety(
                    max_joint_delta=0.1,
                    max_gripper_delta=0.25,
                ),
                JointDeltaToAbsolute(
                    motor_names=MOTOR_NAMES_WITH_GRIPPER,
                    max_delta=0.05,
                    joint_limits=dict(PIPER_SPECS["joint_limits"],**PIPER_SPECS["gripper_limits"])
                ),
            ],
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )
        
        # 关节模式下不需要额外的 EE to joints 转换
        robot_ee_to_joints_processor =  make_default_robot_action_processor()

        #构建info处理的pipeline
        robot_info_processor_joint = RobotProcessorPipeline[tuple[RobotAction, RobotObservation, dict], RobotAction](
                steps=[
                    RobotInfoProcessorStep(robot),
                    JointDeltaToReverseObservationProcessorStep(
                        motor_names=MOTOR_NAMES_WITH_GRIPPER,
                        joint_limits=dict(PIPER_SPECS["joint_limits"],**PIPER_SPECS["gripper_limits"])),
                ],
            to_transition=robot_action_observation_info_to_transition,
            to_output=transition_to_robot_action,
            )
        
    else:  # pose 模式
        # Build pipeline to convert gamepad action to EE action
        gamepad_to_robot_ee_pose_processor = RobotProcessorPipeline[
            tuple[RobotAction, RobotObservation], RobotAction
        ](
            steps=[
                DeltaBoundsAndSafety(
                    max_translation_delta=0.01,
                    max_rotation_delta=4,
                    max_gripper_delta=0.25,
                ),
                EEDeltaToAbsolute(
                    kinematics=kinematics_solver,
                    motor_names=MOTOR_NAMES,
                    use_latched_reference=False,
                ),
                InverseKinematicsEEToJoints(
                    kinematics=kinematics_solver,
                    motor_names=MOTOR_NAMES,
                    joint_limits=PIPER_SPECS["joint_limits"]
                ),
            ],
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )
        
        # Build pipeline to convert EE action to joints action
        # robot_ee_to_joints_processor = RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction](
        #     steps=[
        #         InverseKinematicsEEToJoints(
        #             kinematics=kinematics_solver,
        #             motor_names=MOTOR_NAMES,
        #             joint_limits=PIPER_SPECS["joint_limits"]
        #         ),
        #     ],
        #     to_transition=robot_action_observation_to_transition,
        #     to_output=transition_to_robot_action,
        # )
        robot_ee_to_joints_processor = make_default_robot_action_processor()
        #构建info处理的pipeline
        robot_info_processor_pose = RobotProcessorPipeline[tuple[RobotAction, RobotObservation, dict], RobotAction](
                steps=[
                    RobotInfoProcessorStep(robot),
                    AutoTargetPoseDeltaProcessorStep(teleop=auto_teleop),
                    PoseDeltaToReverseObservationLocalProcessorStep(
                        teleop=auto_teleop,
                        max_gripper_delta=0.1,
                        gripper_tolerance=10.0,
                    )
                ],
            to_transition=robot_action_observation_info_to_transition,
            to_output=transition_to_robot_action,
            )

    # Build pipeline to convert joint observation to EE observation
    robot_joints_to_ee_pose = RobotProcessorPipeline[RobotObservation, RobotObservation](
        steps=[
            ForwardKinematicsJointsToEE(
                kinematics=kinematics_solver,
                motor_names=MOTOR_NAMES,
            )
        ],
        to_transition=observation_to_transition,
        to_output=transition_to_observation,
    )

    # Create the dataset
    # 构建特征字典
    if CONTROL_MODE == "joint":
        teleop_action_processor = gamepad_to_robot_joints_processor
        robot_info_processor = robot_info_processor_joint
    else:
        teleop_action_processor = gamepad_to_robot_ee_pose_processor
        robot_info_processor = robot_info_processor_pose
    
    feature_dicts = [
        aggregate_pipeline_dataset_features(
            pipeline=teleop_action_processor,
            initial_features=create_initial_features(action=auto_teleop.action_features),
            use_videos=True,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=robot_joints_to_ee_pose,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=True,
        )
    ]
    dataset = None
    listener = None

    try:
        if resume:
            dataset = LeRobotDataset(
                repo_id=HF_REPO_ID,
                root=DATA_DIR+HF_REPO_ID,
                batch_encoding_size=1,
            )

            if hasattr(robot, "cameras") and len(robot.cameras) > 0:
                dataset.start_image_writer(
                    # num_processes=cfg.dataset.num_image_writer_processes,
                    num_threads=4,
                )
            sanity_check_dataset_robot_compatibility(dataset, robot, FPS, combine_feature_dicts(*feature_dicts))
        else:
            # Create empty dataset or load existing saved episodes
            sanity_check_dataset_name(HF_REPO_ID, None)
            dataset = LeRobotDataset.create(
                repo_id=HF_REPO_ID,
                fps=FPS,
                root=DATA_DIR+HF_REPO_ID,
                robot_type=robot.name,
                features=combine_feature_dicts(*feature_dicts),
                use_videos=True,
                # image_writer_processes=cfg.dataset.num_image_writer_processes,
                image_writer_threads=4,
                # batch_encoding_size=cfg.dataset.video_encoding_batch_size,
            )


        # Connect the robot and teleoperator
        robot.connect()
        auto_teleop.connect()

        # Initialize the keyboard listener and rerun visualization 
        init_rerun(session_name="gamepad_piper_record")

        if not robot.is_connected or not auto_teleop.is_connected:
            raise ValueError("Robot or teleop is not connected!")

        upper_pose, lower_pose = _load_base_poses(POINTS_PATH)

        print(f"Starting record loop in {CONTROL_MODE} mode with auto teleop...")
        episode_idx = 0
        with VideoEncodingManager(dataset):
            while episode_idx < NUM_EPISODES and not events.get("stop_recording", False):
                print(f"\n=== Episode {episode_idx + 1}/{NUM_EPISODES} ===")
                log_say(f"Recording episode {episode_idx + 1} of {NUM_EPISODES}")
                #upper_pose 右边5个，左边4个，lower_pose 右边5个，左边3个。
                base_pose = upper_pose if episode_idx < 9 else lower_pose
                if episode_idx in [0,1,2,3,4]:
                    y_offset = -0.06
                    temp=episode_idx%5
                elif episode_idx in [9,10,11,12,13]:
                    y_offset = -0.06
                    temp=(episode_idx-9)%5
                elif episode_idx in [14,15,16,17]:
                    y_offset = 0.06
                    temp=(episode_idx-13)%5
                elif episode_idx in [5,6,7,8]:
                    y_offset = 0.06
                    temp=episode_idx%5+1

                plan = build_episode_plan(base_pose=base_pose, y_offset=y_offset*temp, fps=FPS)
                auto_teleop.start_episode(plan)

                teleop_action_processor.reset()
                robot_ee_to_joints_processor.reset()
                robot_joints_to_ee_pose.reset()
                robot_info_processor.reset()
                # Main record loop
                record_loop(
                    robot=robot,
                    events=events,
                    fps=FPS,
                    teleop=auto_teleop,
                    dataset=dataset,
                    control_time_s=EPISODE_TIME_SEC,
                    single_task=TASK_DESCRIPTION,
                    display_data=True,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_ee_to_joints_processor,
                    robot_observation_processor=robot_joints_to_ee_pose,
                    robot_info_processor=robot_info_processor
                )

                # Reset the environment if not stopping or re-recording
                if not events["stop_recording"] and (episode_idx < NUM_EPISODES - 1 or events["rerecord_episode"]):
                    log_say("Reset the environment")
                    #每个新的episode重置robot的状态
                    robot.open_gripper()
                    log_say("夹爪打开")
                    precise_sleep(2)
                    log_say("precise_sleep 2s")
                    robot.reset()
                    log_say("机器人重置")
                    precise_sleep(3)
                    auto_teleop.reset()

                    teleop_action_processor.reset()
                    robot_ee_to_joints_processor.reset()
                    robot_joints_to_ee_pose.reset()
                    robot_info_processor.reset()

                    #因为已经重置了机器人和手柄，所以这里不需要再使用手柄操作重置过程
                    # record_loop(
                    #     robot=robot,
                    #     events=events,
                    #     fps=FPS,
                    #     teleop=None,
                    #     control_time_s=RESET_TIME_SEC,
                    #     single_task=TASK_DESCRIPTION,
                    #     display_data=True,
                    #     teleauto_teleopop_action_processor=teleop_action_processor,
                    #     robot_action_processor=robot_ee_to_joints_processor,
                    #     robot_observation_processor=robot_joints_to_ee_pose,
                    #     robot_info_processor=robot_info_processor
                    # )

                if events["rerecord_episode"]:
                    log_say("Re-recording episode")
                    events["rerecord_episode"] = False
                    events["exit_early"] = False
                    dataset.clear_episode_buffer()
                    continue

                # Save episode
                dataset.save_episode()
                episode_idx += 1
    finally:
        log_say("Stop recording", blocking=True)
        # Clean up
        if dataset:
            # dataset.clear_episode_buffer()
            dataset.finalize()
        if robot.is_connected:
            robot.disconnect()
        if auto_teleop and auto_teleop.is_connected:
            auto_teleop.disconnect()
        if not is_headless() and listener:
            listener.stop()
        # if push_to_hub:
        #     dataset.push_to_hub(tags=cfg.dataset.tags, private=cfg.dataset.private)
        log_say("Exiting")
    return dataset

if __name__ == "__main__":
    main()
