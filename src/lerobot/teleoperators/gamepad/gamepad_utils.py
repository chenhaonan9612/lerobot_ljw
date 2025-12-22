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
import numpy as np
from typing import Any
from ..utils import TeleopEvents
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
        """
        Initialize the controller.

        Supports two modes:
        1. Legacy mode (for GamepadController):
           - x_step_size, y_step_size, z_step_size
        2. Piper mode (for PiperGamepadController):
           - joint_delta_step, translation_delta_step, rotation_delta_step, gripper_delta_step

        Args:
            x_step_size: Base movement step size in meters (legacy mode)
            y_step_size: Base movement step size in meters (legacy mode)
            z_step_size: Base movement step size in meters (legacy mode)
            joint_delta_step: Joint angle delta step size in radians (Piper mode)
            translation_delta_step: Translation delta step size in meters (Piper mode)
            rotation_delta_step: Rotation delta step size in radians (Piper mode)
            gripper_delta_step: Gripper delta step size (Piper mode)
        """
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
        """Start the controller and initialize resources."""
        pass

    def stop(self):
        """Stop the controller and release resources."""
        pass

    def get_deltas(self):
        """Get the current movement deltas (dx, dy, dz) in meters."""
        return 0.0, 0.0, 0.0

    def update(self):
        """Update controller state - call this once per frame."""
        pass

    def __enter__(self):
        """Support for use in 'with' statements."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Ensure resources are released when exiting 'with' block."""
        self.stop()


    def should_intervene(self):
        """Return True if intervention flag was set."""
        return self.intervention_flag

    def gripper_command(self):
        """Return the current gripper command."""
        if self.open_gripper_command == self.close_gripper_command:
            return "stay"
        elif self.open_gripper_command:
            return "open"
        elif self.close_gripper_command:
            return "close"


class KeyboardController(InputController):
    """Generate motion deltas from keyboard input."""

    def __init__(self, x_step_size=1.0, y_step_size=1.0, z_step_size=1.0):
        super().__init__(x_step_size, y_step_size, z_step_size)
        self.key_states = {
            "forward_x": False,
            "backward_x": False,
            "forward_y": False,
            "backward_y": False,
            "forward_z": False,
            "backward_z": False,
            "quit": False,
            "success": False,
            "failure": False,
        }
        self.listener = None

    def start(self):
        """Start the keyboard listener."""
        from pynput import keyboard

        def on_press(key):
            try:
                if key == keyboard.Key.up:
                    self.key_states["forward_x"] = True
                elif key == keyboard.Key.down:
                    self.key_states["backward_x"] = True
                elif key == keyboard.Key.left:
                    self.key_states["forward_y"] = True
                elif key == keyboard.Key.right:
                    self.key_states["backward_y"] = True
                elif key == keyboard.Key.shift:
                    self.key_states["backward_z"] = True
                elif key == keyboard.Key.shift_r:
                    self.key_states["forward_z"] = True
                elif key == keyboard.Key.esc:
                    self.key_states["quit"] = True
                    self.running = False
                    return False
                elif key == keyboard.Key.enter:
                    self.key_states["success"] = True
                    self.episode_end_status = TeleopEvents.SUCCESS
                elif key == keyboard.Key.backspace:
                    self.key_states["failure"] = True
                    self.episode_end_status = TeleopEvents.FAILURE
            except AttributeError:
                pass

        def on_release(key):
            try:
                if key == keyboard.Key.up:
                    self.key_states["forward_x"] = False
                elif key == keyboard.Key.down:
                    self.key_states["backward_x"] = False
                elif key == keyboard.Key.left:
                    self.key_states["forward_y"] = False
                elif key == keyboard.Key.right:
                    self.key_states["backward_y"] = False
                elif key == keyboard.Key.shift:
                    self.key_states["backward_z"] = False
                elif key == keyboard.Key.shift_r:
                    self.key_states["forward_z"] = False
                elif key == keyboard.Key.enter:
                    self.key_states["success"] = False
                elif key == keyboard.Key.backspace:
                    self.key_states["failure"] = False
            except AttributeError:
                pass

        self.listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self.listener.start()

        print("Keyboard controls:")
        print("  Arrow keys: Move in X-Y plane")
        print("  Shift and Shift_R: Move in Z axis")
        print("  Enter: End episode with SUCCESS")
        print("  Backspace: End episode with FAILURE")
        print("  ESC: Exit")

    def stop(self):
        """Stop the keyboard listener."""
        if self.listener and self.listener.is_alive():
            self.listener.stop()

    def get_deltas(self):
        """Get the current movement deltas from keyboard state."""
        delta_x = delta_y = delta_z = 0.0

        if self.key_states["forward_x"]:
            delta_x += self.x_step_size
        if self.key_states["backward_x"]:
            delta_x -= self.x_step_size
        if self.key_states["forward_y"]:
            delta_y += self.y_step_size
        if self.key_states["backward_y"]:
            delta_y -= self.y_step_size
        if self.key_states["forward_z"]:
            delta_z += self.z_step_size
        if self.key_states["backward_z"]:
            delta_z -= self.z_step_size

        return delta_x, delta_y, delta_z


class GamepadController(InputController):
    """Generate motion deltas from gamepad input."""

    def __init__(self, x_step_size=1.0, y_step_size=1.0, z_step_size=1.0, deadzone=0.1):
        super().__init__(x_step_size, y_step_size, z_step_size)
        self.deadzone = deadzone
        self.joystick = None
        self.intervention_flag = False

    def start(self):
        """Initialize pygame and the gamepad."""
        import pygame

        pygame.init()
        pygame.joystick.init()

        if pygame.joystick.get_count() == 0:
            logging.error("No gamepad detected. Please connect a gamepad and try again.")
            self.running = False
            return

        self.joystick = pygame.joystick.Joystick(0)
        self.joystick.init()
        logging.info(f"Initialized gamepad: {self.joystick.get_name()}")

        print("Gamepad controls:")
        print("  Left analog stick: Move in X-Y plane")
        print("  Right analog stick (vertical): Move in Z axis")
        print("  B/Circle button: Exit")
        print("  Y/Triangle button: End episode with SUCCESS")
        print("  A/Cross button: End episode with FAILURE")
        print("  X/Square button: Rerecord episode")

    def stop(self):
        """Clean up pygame resources."""
        import pygame

        if pygame.joystick.get_init():
            if self.joystick:
                self.joystick.quit()
            pygame.joystick.quit()
        pygame.quit()

    def update(self):
        """Process pygame events to get fresh gamepad readings."""
        import pygame

        for event in pygame.event.get():
            if event.type == pygame.JOYBUTTONDOWN:
                if event.button == 3:
                    self.episode_end_status = TeleopEvents.SUCCESS
                # A button (1) for failure
                elif event.button == 1:
                    self.episode_end_status = TeleopEvents.FAILURE
                # X button (0) for rerecord
                elif event.button == 0:
                    self.episode_end_status = TeleopEvents.RERECORD_EPISODE

                # RB button (6) for closing gripper
                elif event.button == 6:
                    self.close_gripper_command = True

                # LT button (7) for opening gripper
                elif event.button == 7:
                    self.open_gripper_command = True

            # Reset episode status on button release
            elif event.type == pygame.JOYBUTTONUP:
                if event.button in [0, 2, 3]:
                    self.episode_end_status = None

                elif event.button == 6:
                    self.close_gripper_command = False

                elif event.button == 7:
                    self.open_gripper_command = False

            # Check for RB button (typically button 5) for intervention flag
            if self.joystick.get_button(5):
                self.intervention_flag = True
            else:
                self.intervention_flag = False

    def get_deltas(self):
        """Get the current movement deltas from gamepad state."""
        import pygame

        try:
            # Read joystick axes
            # Left stick X and Y (typically axes 0 and 1)
            y_input = self.joystick.get_axis(0)  # Up/Down (often inverted)
            x_input = self.joystick.get_axis(1)  # Left/Right

            # Right stick Y (typically axis 3 or 4)
            z_input = self.joystick.get_axis(3)  # Up/Down for Z

            # Apply deadzone to avoid drift
            x_input = 0 if abs(x_input) < self.deadzone else x_input
            y_input = 0 if abs(y_input) < self.deadzone else y_input
            z_input = 0 if abs(z_input) < self.deadzone else z_input

            # Calculate deltas (note: may need to invert axes depending on controller)
            delta_x = -x_input * self.x_step_size  # Forward/backward
            delta_y = -y_input * self.y_step_size  # Left/right
            delta_z = -z_input * self.z_step_size  # Up/down

            return delta_x, delta_y, delta_z

        except pygame.error:
            logging.error("Error reading gamepad. Is it still connected?")
            return 0.0, 0.0, 0.0


class GamepadControllerHID(InputController):
    """Generate motion deltas from gamepad input using HIDAPI."""

    def __init__(
        self,
        x_step_size=1.0,
        y_step_size=1.0,
        z_step_size=1.0,
        deadzone=0.1,
    ):
        """
        Initialize the HID gamepad controller.

        Args:
            step_size: Base movement step size in meters
            z_scale: Scaling factor for Z-axis movement
            deadzone: Joystick deadzone to prevent drift
        """
        super().__init__(x_step_size, y_step_size, z_step_size)
        self.deadzone = deadzone
        self.device = None
        self.device_info = None

        # Movement values (normalized from -1.0 to 1.0)
        self.left_x = 0.0
        self.left_y = 0.0
        self.right_x = 0.0
        self.right_y = 0.0

        # Button states
        self.buttons = {}

    def find_device(self):
        """Look for the gamepad device by vendor and product ID."""
        import hid

        devices = hid.enumerate()
        for device in devices:
            device_name = device["product_string"]
            if any(controller in device_name for controller in ["Logitech", "Xbox", "PS4", "PS5"]):
                return device

        logging.error(
            "No gamepad found, check the connection and the product string in HID to add your gamepad"
        )
        return None

    def start(self):
        """Connect to the gamepad using HIDAPI."""
        import hid

        self.device_info = self.find_device()
        if not self.device_info:
            self.running = False
            return

        try:
            logging.info(f"Connecting to gamepad at path: {self.device_info['path']}")
            self.device = hid.device()
            self.device.open_path(self.device_info["path"])
            self.device.set_nonblocking(1)

            manufacturer = self.device.get_manufacturer_string()
            product = self.device.get_product_string()
            logging.info(f"Connected to {manufacturer} {product}")

            logging.info("Gamepad controls (HID mode):")
            logging.info("  Left analog stick: Move in X-Y plane")
            logging.info("  Right analog stick: Move in Z axis (vertical)")
            logging.info("  Button 1/B/Circle: Exit")
            logging.info("  Button 2/A/Cross: End episode with SUCCESS")
            logging.info("  Button 3/X/Square: End episode with FAILURE")

        except OSError as e:
            logging.error(f"Error opening gamepad: {e}")
            logging.error("You might need to run this with sudo/admin privileges on some systems")
            self.running = False

    def stop(self):
        """Close the HID device connection."""
        if self.device:
            self.device.close()
            self.device = None

    def update(self):
        """
        Read and process the latest gamepad data.
        Due to an issue with the HIDAPI, we need to read the read the device several times in order to get a stable reading
        """
        for _ in range(10):
            self._update()

    def _update(self):
        """Read and process the latest gamepad data."""
        if not self.device or not self.running:
            return

        try:
            # Read data from the gamepad
            data = self.device.read(64)
            # Interpret gamepad data - this will vary by controller model
            # These offsets are for the Logitech RumblePad 2
            if data and len(data) >= 8:
                # Normalize joystick values from 0-255 to -1.0-1.0
                self.left_y = (data[1] - 128) / 128.0
                self.left_x = (data[2] - 128) / 128.0
                self.right_x = (data[3] - 128) / 128.0
                self.right_y = (data[4] - 128) / 128.0

                # Apply deadzone
                self.left_y = 0 if abs(self.left_y) < self.deadzone else self.left_y
                self.left_x = 0 if abs(self.left_x) < self.deadzone else self.left_x
                self.right_x = 0 if abs(self.right_x) < self.deadzone else self.right_x
                self.right_y = 0 if abs(self.right_y) < self.deadzone else self.right_y

                # Parse button states (byte 5 in the Logitech RumblePad 2)
                buttons = data[5]

                # Check if RB is pressed then the intervention flag should be set
                self.intervention_flag = data[6] in [2, 6, 10, 14]

                # Check if RT is pressed
                self.open_gripper_command = data[6] in [8, 10, 12]

                # Check if LT is pressed
                self.close_gripper_command = data[6] in [4, 6, 12]

                # Check if Y/Triangle button (bit 7) is pressed for saving
                # Check if X/Square button (bit 5) is pressed for failure
                # Check if A/Cross button (bit 4) is pressed for rerecording
                if buttons & 1 << 7:
                    self.episode_end_status = TeleopEvents.SUCCESS
                elif buttons & 1 << 5:
                    self.episode_end_status = TeleopEvents.FAILURE
                elif buttons & 1 << 4:
                    self.episode_end_status = TeleopEvents.RERECORD_EPISODE
                else:
                    self.episode_end_status = None

        except OSError as e:
            logging.error(f"Error reading from gamepad: {e}")

    def get_deltas(self):
        """Get the current movement deltas from gamepad state."""
        # Calculate deltas - invert as needed based on controller orientation
        delta_x = -self.left_x * self.x_step_size  # Forward/backward
        delta_y = -self.left_y * self.y_step_size  # Left/right
        delta_z = -self.right_y * self.z_step_size  # Up/down

        return delta_x, delta_y, delta_z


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
        """
        Args:
            joint_delta_step: 关节角度增量步长（弧度）
            translation_delta_step: 平移增量步长（米）
            rotation_delta_step: 旋转增量步长（度，因为 EEDeltaToAbsolute 使用 degrees=True）
            gripper_delta_step: 夹爪增量步长（比例）
            control_mode: 控制模式 ("joint" 或 "pose")
            deadzone: 摇杆死区阈值（0-1），低于此值的输入被忽略
        """
        if pygame is None:
            raise ImportError("pygame is required. Install it with: pip install pygame")
        
        # 调用父类初始化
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
# 运动学求解器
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

         # Clear screen and print status information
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
        # self.print_state()
        
        current_time = time.time()
        
        for event in pygame.event.get():
            if event.type == pygame.JOYBUTTONDOWN:
                if event.button == self.button_map.get('lb', 4):
                    # 记录LB按下时间
                    self.lb_press_start_time = current_time
                elif event.button == self.button_map.get('rb', 5):
                    # 记录RB按下时间
                    self.rb_press_start_time = current_time
                elif event.button == self.button_map.get('b', 1):
                    # B按钮：回到初始位置（按下时触发一次）
                    self.go_home_triggered = True
                    logging.info("触发回到初始位置")
            
            elif event.type == pygame.JOYBUTTONUP:
                # B按钮释放不需要处理，因为go_home只触发一次
                if event.button == self.button_map.get('lb', 4):
                    # LB短按：降低速度因子
                    if self.lb_press_start_time and (current_time - self.lb_press_start_time) < self.long_press_threshold:
                        self.speed_factor_index = max(0, self.speed_factor_index - 1)
                        logging.info(f"速度因子: {self.speed_factors[self.speed_factor_index]}x")
                    self.lb_press_start_time = None
                elif event.button == self.button_map.get('rb', 5):
                    # RB短按：提高速度因子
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
        """
        获取当前的增量控制信号
        
        Returns:
            dict: 增量字典，根据控制模式包含不同的键：
                - 关节模式: {joint_1_delta, ..., joint_6_delta, gripper_delta}
                - 位姿模式: {x_delta, y_delta, z_delta, roll_delta, pitch_delta, yaw_delta, gripper_delta}
        """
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
        """
        获取关节空间增量
        
        返回格式: {joint_1_delta, joint_2_delta, ..., joint_6_delta}
        """
        # 读取摇杆值
        left_x = self._get_axis_value('left_x')
        left_y = self._get_axis_value('left_y')
        right_x = self._get_axis_value('right_x')
        right_y = self._get_axis_value('right_y')
        hat = self._get_hat_value('dpad')
        
        # 计算各关节增量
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
        """
        获取位姿空间增量
        
        返回格式: {x_delta, y_delta, z_delta, roll_delta, pitch_delta, yaw_delta}
        
        增量是在局部坐标系（末端执行器坐标系）中定义的。
        """
        # 读取摇杆值
        left_x = self._get_axis_value('left_x')
        left_y = self._get_axis_value('left_y')
        right_x = self._get_axis_value('right_x')
        right_y = self._get_axis_value('right_y')
        hat = self._get_hat_value('dpad')
        
        # 计算位姿增量（局部坐标系）
        deltas = {
            "x_delta": left_y * self.translation_delta_step * speed_factor,  # 前后
            "y_delta": -left_x * self.translation_delta_step * speed_factor,  # 左右
            "z_delta": -right_y * self.translation_delta_step * speed_factor,  # 上下
            "roll_delta": hat[0] * self.rotation_delta_step * speed_factor,  # 滚转
            "pitch_delta": -hat[1] * self.rotation_delta_step * speed_factor,  # 俯仰
            "yaw_delta": right_x * self.rotation_delta_step * speed_factor,  # 偏航
        }
        
        return deltas
    
    def get_gripper_delta(self) -> float:
        """
        获取夹爪增量
        
        逻辑：
        - LT（左扳机）：闭合夹爪（减小gripper_state）
        - RT（右扳机）：打开夹爪（增大gripper_state）
        
        Returns:
            float: 夹爪增量（负值表示闭合，正值表示打开）
        """
        if not self.running or self.joystick is None:
            return 0.0
        
        speed_factor = self.speed_factors[self.speed_factor_index]
        
        left_trigger = self._get_axis_value('left_trigger')
        right_trigger = self._get_axis_value('right_trigger')
        
        # 初始化
        if not self.gripper_initialized:
            self.gripper_initialized = True
            return 0.0

        delta = 0.0
        
        # 处理左扳机（闭合夹爪）
        if left_trigger > 0:
            # 正常减小
            delta = -left_trigger * self.gripper_delta_step * speed_factor
            # new_state = max(0, self.gripper_state + delta)
            # gripper_delta = new_state - self.gripper_state
            self.gripper_state += delta

        # 处理右扳机（打开夹爪）
        if right_trigger > 0:
            # 正常增加（前提是没有用左扳机跳跃过）
            delta = right_trigger * self.gripper_delta_step * speed_factor
            # new_state = min(10, self.gripper_state + delta)
            # gripper_delta = new_state - self.gripper_state
            self.gripper_state += delta

        return delta
    
    def _apply_deadzone(self, value: float) -> float:
        """应用死区过滤"""
        return value if abs(value) > self.deadzone else 0.0
    
    def _get_axis_value(self, axis_name: str) -> float:
        """获取轴值（应用死区）"""
        if axis_name not in self.axis_map:
            return 0.0
        
        axis_index = self.axis_map[axis_name]
        if axis_index >= self.joystick.get_numaxes():
            return 0.0
        
        value = self.joystick.get_axis(axis_index)
        
        # 扳机范围转换 [-1, 1] -> [0, 1]
        if axis_name in ['left_trigger', 'right_trigger']:
            return (value + 1) / 2
        
        # 应用死区（扳机不需要死区）
        if axis_name not in ['left_trigger', 'right_trigger']:
            value = self._apply_deadzone(value)
        
        return value
    
    def _get_hat_value(self, hat_name: str) -> tuple[int, int]:
        """获取方向键值"""
        if hat_name not in self.hat_map:
            return (0, 0)
        
        hat_index = self.hat_map[hat_name]
        if hat_index >= self.joystick.get_numhats():
            return (0, 0)
        
        return self.joystick.get_hat(hat_index)


    def get_info(self) -> dict[str, Any]:
        """
        Retrieve the current info from the telelop device.

        Returns:
            dict[str, Any]: A flat dictionary representing the telelop device's current info. 
        """
        return {
            "movement_speed": self.movement_speeds[self.movement_speed_index],
            "go_home_triggered": self.go_home_triggered
        }
    