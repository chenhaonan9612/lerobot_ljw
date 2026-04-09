#!/usr/bin/env python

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
import os
import sys
import logging
from typing import Any
import time
try:
    import pygame
except ImportError:
    pygame = None


class InputController:
    """Base class for input controllers that generate motion deltas."""

    def __init__(
        self,
        x_step_size=None,
        y_step_size=None,
        z_step_size=None,
        joint_delta_step=None,
        translation_delta_step=None,
        rotation_delta_step=None,
        gripper_delta_step=None,
    ):
        # Legacy mode parameters
        self.x_step_size = x_step_size if x_step_size is not None else 1.0
        self.y_step_size = y_step_size if y_step_size is not None else 1.0
        self.z_step_size = z_step_size if z_step_size is not None else 1.0

        # Piper mode parameters
        self.joint_delta_step = joint_delta_step if joint_delta_step is not None else 0.00872665
        self.translation_delta_step = translation_delta_step if translation_delta_step is not None else 0.001
        self.rotation_delta_step = rotation_delta_step if rotation_delta_step is not None else 0.00872665
        self.gripper_delta_step = gripper_delta_step if gripper_delta_step is not None else 0.1

        # Common state
        self.running = True
        self.intervention_flag = False
        self.open_gripper_command = False
        self.close_gripper_command = False

    def start(self):
        pass

    def stop(self):
        pass

    def get_deltas(self):
        return 0.0, 0.0, 0.0

    def update(self):
        pass

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    def should_intervene(self):
        return self.intervention_flag

    def gripper_command(self):
        if self.open_gripper_command == self.close_gripper_command:
            return "stay"
        elif self.open_gripper_command:
            return "open"
        elif self.close_gripper_command:
            return "close"


class PiperGamepadController(InputController):
    """
    Piper 机械臂手柄控制器（增量输出版本）

    处理手柄输入并生成增量控制信号：
    - 关节模式：返回关节角度增量 (joint_1_delta, ..., joint_6_delta)
    - 位姿模式：返回位姿增量 (delta_x, delta_y, delta_z, delta_roll, delta_pitch, delta_yaw)

    所有绝对值计算和状态维护由 pipeline 处理。
    """

    def __init__(
        self,
        joint_delta_step: float = 0.00872665 *10,  # 弧度，步长对应5度
        translation_delta_step: float = 0.003,  # 3mm
        rotation_delta_step: float = 3 ,  # 3 度（注意：EEDeltaToAbsolute 使用 degrees=True）
        gripper_delta_step: float = 0.1,  # 10% 步长
        control_mode: str = "joint",
        deadzone: float = 0.1,  # 摇杆死区，防止漂移
    ):
        if pygame is None:
            raise ImportError("pygame is required. Install it with: pip install pygame")

        super().__init__(
            joint_delta_step=joint_delta_step,
            translation_delta_step=translation_delta_step,
            rotation_delta_step=rotation_delta_step,
            gripper_delta_step=gripper_delta_step,
        )

        self.control_mode = control_mode
        self.deadzone = deadzone

        # 速度倍率控制
        self.speed_factors = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
        self.speed_factor_index = 3  # 默认 2.0x
        #关节运行速度
        self.movement_speeds = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        self.movement_speed_index = 9   # Default 100%

        # 长按LB/RB调整速度的状态
        self.lb_press_start_time = None
        self.rb_press_start_time = None
        self.long_press_threshold = 0.5  # 长按阈值（秒）
        self.speed_adjust_interval = 0.2  # 速度调整间隔（秒）
        self.last_speed_adjust_time = 0

        # 回到初始位置标志（按下时触发一次）
        self.go_home_triggered = False

        # 夹爪控制状态
        self.last_left_trigger = 0
        self.last_right_trigger = 0
        self.gripper_initialized = False
        self.gripper_state = 0  # 夹爪开合度 (0-1)

        # 手柄相关
        self.joystick = None

        # 平台相关映射
        self._setup_platform_mappings()

    def _setup_platform_mappings(self):
        """设置按钮和摇杆映射"""
        if sys.platform == "win32":
            self.button_map = {
                'a': 0, 'b': 1, 'x': 2, 'y': 3,
                'lb': 4, 'rb': 5, 'back': 6, 'start': 7,
                'l3': 8, 'r3': 9, 'home': 10,
            }
            self.axis_map = {
                'left_x': 0, 'left_y': 1, 'right_x': 2, 'right_y': 3,
                'left_trigger': 4, 'right_trigger': 5,
            }
        else:
            self.button_map = {
                'a': 0, 'b': 1, 'x': 2, 'y': 3,
                'lb': 4, 'rb': 5, 'back': 6, 'start': 7,
                'home': 8, 'l3': 9, 'r3': 10,
            }
            self.axis_map = {
                'left_x': 0, 'left_y': 1, 'right_x': 3, 'right_y': 4,
                'left_trigger': 2, 'right_trigger': 5,
            }

        self.hat_map = {'dpad': 0}

    def start(self):
        """启动控制器"""
        pygame.init()
        pygame.joystick.init()

        if pygame.joystick.get_count() == 0:
            logging.error("未检测到手柄，请连接手柄后重试")
            self.running = False
            return

        self.joystick = pygame.joystick.Joystick(0)
        self.joystick.init()
        logging.info(f"已初始化手柄: {self.joystick.get_name()}")

        self.running = True

        logging.info("手柄控制说明:")
        logging.info("  左摇杆: 控制关节1和2 (关节模式) 或 XY平移 (位姿模式)")
        logging.info("  右摇杆: 控制关节3和6 (关节模式) 或 Z平移和Yaw旋转 (位姿模式)")
        logging.info("  方向键: 控制关节4和5 (关节模式) 或 Roll和Pitch旋转 (位姿模式)")
        logging.info("  LT/RT: 夹爪闭合/打开")
        logging.info("  LB/RB: 降低/提高速度 (短按调整速度因子，长按调整关节运行速度)")
        logging.info("  Start: 切换关节/位姿模式")
        logging.info("  B: 回到初始位置")

    def print_state(self):
        """Print current status of robot arm"""
        os.system('cls' if os.name == 'nt' else 'clear')

        print("=== Robot Arm Control Status ===")
        print(f"Command mode: {self.control_mode}")
        print(f"Speed factor: x{self.speed_factors[self.speed_factor_index]}")
        print(f"Movement speed: {self.movement_speeds[self.movement_speed_index]}%")
        print(f"Gripper state: {self.gripper_state:.1f}%")

        print("=== 手柄控制说明 === ")
        print("  左摇杆: 控制关节1和2 (关节模式) 或 XY平移 (位姿模式)")
        print("  右摇杆: 控制关节3和6 (关节模式) 或 Z平移和Yaw旋转 (位姿模式)")
        print("  方向键: 控制关节4和5 (关节模式) 或 Roll和Pitch旋转 (位姿模式)")
        print("  LT/RT: 夹爪闭合/打开")
        print("  LB/RB: 降低/提高速度 (短按调整速度因子，长按调整关节运行速度)")
        print("  B: 回到初始位置")

    def stop(self):
        """停止控制器"""
        self.running = False

        if self.joystick is not None:
            try:
                self.joystick.quit()
            except:
                pass

        if pygame is not None:
            try:
                pygame.quit()
            except:
                pass

    def update(self):
        """更新控制器状态（处理事件）"""
        if not self.running:
            return

        current_time = time.time()

        for event in pygame.event.get():
            if event.type == pygame.JOYBUTTONDOWN:
                if event.button == self.button_map.get('lb', 4):
                    self.lb_press_start_time = current_time
                elif event.button == self.button_map.get('rb', 5):
                    self.rb_press_start_time = current_time
                elif event.button == self.button_map.get('b', 1):
                    self.go_home_triggered = True
                    logging.info("触发回到初始位置")

            elif event.type == pygame.JOYBUTTONUP:
                if event.button == self.button_map.get('lb', 4):
                    if self.lb_press_start_time and (current_time - self.lb_press_start_time) < self.long_press_threshold:
                        self.speed_factor_index = max(0, self.speed_factor_index - 1)
                        logging.info(f"速度因子: {self.speed_factors[self.speed_factor_index]}x")
                    self.lb_press_start_time = None
                elif event.button == self.button_map.get('rb', 5):
                    if self.rb_press_start_time and (current_time - self.rb_press_start_time) < self.long_press_threshold:
                        self.speed_factor_index = min(len(self.speed_factors) - 1, self.speed_factor_index + 1)
                        logging.info(f"速度因子: {self.speed_factors[self.speed_factor_index]}x")
                    self.rb_press_start_time = None

        # 检查长按LB/RB调整关节运行速度
        if self.lb_press_start_time and (current_time - self.lb_press_start_time) >= self.long_press_threshold:
            if current_time - self.last_speed_adjust_time >= self.speed_adjust_interval:
                self.movement_speed_index = max(0, self.movement_speed_index - 1)
                logging.info(f"关节运行速度: {self.movement_speeds[self.movement_speed_index]}%")
                self.last_speed_adjust_time = current_time

        if self.rb_press_start_time and (current_time - self.rb_press_start_time) >= self.long_press_threshold:
            if current_time - self.last_speed_adjust_time >= self.speed_adjust_interval:
                self.movement_speed_index = min(len(self.movement_speeds) - 1, self.movement_speed_index + 1)
                logging.info(f"关节运行速度: {self.movement_speeds[self.movement_speed_index]}%")
                self.last_speed_adjust_time = current_time

        # 检查干预标志（通过LB+RB同时按下）
        lb_pressed = self.joystick.get_button(self.button_map.get('lb', 4))
        rb_pressed = self.joystick.get_button(self.button_map.get('rb', 5))
        self.intervention_flag = lb_pressed and rb_pressed

    def get_deltas(self):
        if not self.running or self.joystick is None:
            if self.control_mode == "joint":
                return {f"joint_{i+1}_delta": 0.0 for i in range(6)}
            else:
                return {
                    "x_delta": 0.0, "y_delta": 0.0, "z_delta": 0.0,
                    "roll_delta": 0.0, "pitch_delta": 0.0, "yaw_delta": 0.0,
                }

        speed_factor = self.speed_factors[self.speed_factor_index]

        if self.control_mode == "joint":
            return self._get_joint_deltas(speed_factor)
        else:
            return self._get_pose_deltas(speed_factor)

    def _get_joint_deltas(self, speed_factor: float) -> dict:
        left_x = self._get_axis_value('left_x')
        left_y = self._get_axis_value('left_y')
        right_x = self._get_axis_value('right_x')
        right_y = self._get_axis_value('right_y')
        hat = self._get_hat_value('dpad')

        deltas = {
            "joint_1_delta": -left_x * self.joint_delta_step * speed_factor,
            "joint_2_delta": -left_y * self.joint_delta_step * speed_factor,
            "joint_3_delta": right_y * self.joint_delta_step * speed_factor,
            "joint_4_delta": hat[0] * self.joint_delta_step * speed_factor,
            "joint_5_delta": -hat[1] * self.joint_delta_step * speed_factor,
            "joint_6_delta": right_x * self.joint_delta_step * speed_factor,
        }

        return deltas

    def _get_pose_deltas(self, speed_factor: float) -> dict:
        left_x = self._get_axis_value('left_x')
        left_y = self._get_axis_value('left_y')
        right_x = self._get_axis_value('right_x')
        right_y = self._get_axis_value('right_y')
        hat = self._get_hat_value('dpad')

        deltas = {
            "x_delta": left_y * self.translation_delta_step * speed_factor,
            "y_delta": -left_x * self.translation_delta_step * speed_factor,
            "z_delta": -right_y * self.translation_delta_step * speed_factor,
            "roll_delta": hat[0] * self.rotation_delta_step * speed_factor,
            "pitch_delta": -hat[1] * self.rotation_delta_step * speed_factor,
            "yaw_delta": right_x * self.rotation_delta_step * speed_factor,
        }

        return deltas

    def get_gripper_delta(self) -> float:
        if not self.running or self.joystick is None:
            return 0.0

        speed_factor = self.speed_factors[self.speed_factor_index]

        left_trigger = self._get_axis_value('left_trigger')
        right_trigger = self._get_axis_value('right_trigger')

        if not self.gripper_initialized:
            self.gripper_initialized = True
            return 0.0

        delta = 0.0

        if left_trigger > 0:
            delta = -left_trigger * self.gripper_delta_step * speed_factor
            self.gripper_state += delta

        if right_trigger > 0:
            delta = right_trigger * self.gripper_delta_step * speed_factor
            self.gripper_state += delta

        return delta

    def _apply_deadzone(self, value: float) -> float:
        return value if abs(value) > self.deadzone else 0.0

    def _get_axis_value(self, axis_name: str) -> float:
        if axis_name not in self.axis_map:
            return 0.0

        axis_index = self.axis_map[axis_name]
        if axis_index >= self.joystick.get_numaxes():
            return 0.0

        value = self.joystick.get_axis(axis_index)

        if axis_name in ['left_trigger', 'right_trigger']:
            return (value + 1) / 2

        if axis_name not in ['left_trigger', 'right_trigger']:
            value = self._apply_deadzone(value)

        return value

    def _get_hat_value(self, hat_name: str) -> tuple[int, int]:
        if hat_name not in self.hat_map:
            return (0, 0)

        hat_index = self.hat_map[hat_name]
        if hat_index >= self.joystick.get_numhats():
            return (0, 0)

        return self.joystick.get_hat(hat_index)

    def get_info(self) -> dict[str, Any]:
        return {
            "movement_speed": self.movement_speeds[self.movement_speed_index],
            "go_home_triggered": self.go_home_triggered
        }
