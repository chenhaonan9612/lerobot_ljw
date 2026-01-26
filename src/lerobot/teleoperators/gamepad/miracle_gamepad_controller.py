#!/usr/bin/env python
"""
MiracleRobot Gamepad Controller.

A specialized gamepad controller for MiracleRobot, based on PiperGamepadController.
This class can be extended with MiracleRobot-specific button functions in the future.
"""

import logging
import sys
import threading
import time
from typing import Any

try:
    import pygame
except ImportError:
    pygame = None

try:
    from pynput import keyboard
except ImportError:
    keyboard = None

from .gamepad_utils import InputController


class MiracleGamepadController(InputController):
    """
    MiracleRobot gamepad controller (delta output version).

    Handles gamepad input and generates delta control signals:
    - Pose mode: returns pose deltas (x_delta, y_delta, z_delta, roll_delta, pitch_delta, yaw_delta)
    - Hand control: keyboard 1-6 for different grasp types

    All absolute value calculations and state maintenance are handled by the pipeline.
    """

    def __init__(
        self,
        translation_delta_step: float = 0.005,  #7mm
        rotation_delta_step: float = 0.8,  # 2 degrees
        gripper_delta_step: float = 0.1,  # 10% step (deprecated, use hand_state)
        deadzone: float = 0.4,
    ):
        if pygame is None:
            raise ImportError("pygame is required. Install it with: pip install pygame")

        super().__init__(
            joint_delta_step=0.0,  # Not used in pose mode
            translation_delta_step=translation_delta_step,
            rotation_delta_step=rotation_delta_step,
            gripper_delta_step=gripper_delta_step,
        )

        self.deadzone = deadzone

        # Speed factor control
        self.speed_factors = [0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
        self.speed_factor_index = 3  # Default 2.0x

        # Movement speed
        self.movement_speeds = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        self.movement_speed_index = 9  # Default 100%

        # Long press LB/RB for speed adjustment
        self.lb_press_start_time = None
        self.rb_press_start_time = None
        self.long_press_threshold = 0.5
        self.speed_adjust_interval = 0.2
        self.last_speed_adjust_time = 0

        # Go home flag
        self.go_home_triggered = False

        # Gripper state (deprecated)
        self.last_left_trigger = 0
        self.last_right_trigger = 0
        self.gripper_initialized = False
        self.gripper_state = 0

        # Hand state (1-6, 0 means no change)
        self._current_hand_state = 0
        self._hand_state_lock = threading.Lock()
        self._keyboard_listener = None

        # Joystick
        self.joystick = None

        # Platform mappings
        self._setup_platform_mappings()

    def _setup_platform_mappings(self):
        """Setup button and axis mappings."""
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
        """Start the controller."""
        pygame.init()
        pygame.joystick.init()

        if pygame.joystick.get_count() == 0:
            logging.error("No gamepad detected")
            self.running = False
            return

        self.joystick = pygame.joystick.Joystick(0)
        self.joystick.init()
        logging.info(f"Initialized gamepad: {self.joystick.get_name()}")

        # 清空初始化时积累的事件，避免误触发
        pygame.event.clear()

        self.running = True

        # Start keyboard listener for hand control
        if keyboard is not None:
            self._keyboard_listener = keyboard.Listener(on_press=self._on_key_press)
            self._keyboard_listener.start()
            logging.info("Keyboard listener started for hand control (keys 1-6)")
        else:
            logging.warning("pynput not installed, keyboard hand control disabled")

        logging.info("MiracleRobot Gamepad Controls:")
        logging.info("  Left stick: XY translation")
        logging.info("  Right stick: Z translation / Yaw rotation")
        logging.info("  D-pad: Roll / Pitch rotation")
        logging.info("  LB/RB: Speed adjustment")
        logging.info("  B: Go home")
        logging.info("  Keyboard 1-6: Hand grasp types")

    def _on_key_press(self, key):
        """Handle keyboard press for hand control."""
        try:
            if hasattr(key, 'char') and key.char in '01234567':
                with self._hand_state_lock:
                    self._current_hand_state = int(key.char)
                logging.info(f"Hand state set to: {self._current_hand_state}")
        except AttributeError:
            pass

    def stop(self):
        """Stop the controller."""
        self.running = False

        # Stop keyboard listener
        if self._keyboard_listener is not None:
            try:
                self._keyboard_listener.stop()
            except:
                pass
            self._keyboard_listener = None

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
        """Update controller state."""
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
                    logging.info("Go home triggered")
                elif event.button == self.button_map.get('y', 3):
                    self._current_hand_state = 1
                    logging.info("Hand state set to: 1")

            elif event.type == pygame.JOYBUTTONUP:
                if event.button == self.button_map.get('lb', 4):
                    if self.lb_press_start_time and (current_time - self.lb_press_start_time) < self.long_press_threshold:
                        self.speed_factor_index = max(0, self.speed_factor_index - 1)
                        logging.info(f"Speed factor: {self.speed_factors[self.speed_factor_index]}x")
                    self.lb_press_start_time = None
                elif event.button == self.button_map.get('rb', 5):
                    if self.rb_press_start_time and (current_time - self.rb_press_start_time) < self.long_press_threshold:
                        self.speed_factor_index = min(len(self.speed_factors) - 1, self.speed_factor_index + 1)
                        logging.info(f"Speed factor: {self.speed_factors[self.speed_factor_index]}x")
                    self.rb_press_start_time = None

        # Long press LB/RB for movement speed
        if self.lb_press_start_time and (current_time - self.lb_press_start_time) >= self.long_press_threshold:
            if current_time - self.last_speed_adjust_time >= self.speed_adjust_interval:
                self.movement_speed_index = max(0, self.movement_speed_index - 1)
                logging.info(f"Movement speed: {self.movement_speeds[self.movement_speed_index]}%")
                self.last_speed_adjust_time = current_time

        if self.rb_press_start_time and (current_time - self.rb_press_start_time) >= self.long_press_threshold:
            if current_time - self.last_speed_adjust_time >= self.speed_adjust_interval:
                self.movement_speed_index = min(len(self.movement_speeds) - 1, self.movement_speed_index + 1)
                logging.info(f"Movement speed: {self.movement_speeds[self.movement_speed_index]}%")
                self.last_speed_adjust_time = current_time

        # Intervention flag (LB+RB)
        lb_pressed = self.joystick.get_button(self.button_map.get('lb', 4))
        rb_pressed = self.joystick.get_button(self.button_map.get('rb', 5))
        self.intervention_flag = lb_pressed and rb_pressed

    def get_deltas(self) -> dict:
        """Get pose space deltas."""
        if not self.running or self.joystick is None:
            return {
                "x_delta": 0.0, "y_delta": 0.0, "z_delta": 0.0,
                "roll_delta": 0.0, "pitch_delta": 0.0, "yaw_delta": 0.0,
            }

        speed_factor = self.speed_factors[self.speed_factor_index]

        # 获取原始轴值（已在 _get_axis_value 中应用死区）
        left_x = self._get_axis_value('left_x')
        left_y = self._get_axis_value('left_y')
        right_x = self._get_axis_value('right_x')
        right_y = self._get_axis_value('right_y')
        hat = self._get_hat_value('dpad')

        deltas = {
            "x_delta": -left_y * self.translation_delta_step * speed_factor,
            "y_delta": -left_x * self.translation_delta_step * speed_factor,
            "z_delta": -right_y * self.translation_delta_step * speed_factor,
            "roll_delta": -hat[1] * self.rotation_delta_step * speed_factor,
            "pitch_delta": -hat[0] * self.rotation_delta_step * speed_factor,
            "yaw_delta": right_x * self.rotation_delta_step * speed_factor,
        }

        # Log non-zero deltas
        if any(abs(v) > 0.001 for v in deltas.values()):
            logging.info(f"[Gamepad] xyz=({deltas['x_delta']:.4f}, {deltas['y_delta']:.4f}, {deltas['z_delta']:.4f}) "
                        f"rpy=({deltas['roll_delta']:.2f}, {deltas['pitch_delta']:.2f}, {deltas['yaw_delta']:.2f})")

        return deltas

    def get_gripper_delta(self) -> float:
        """Get gripper delta. (Deprecated: use get_hand_state instead)

        Triggers now control hand_state:
        - left_trigger pressed: set hand_state to 6 (open)
        - right_trigger pressed: set hand_state to 2 (bottle grasp)
        """
        if not self.running or self.joystick is None:
            return 0.0

        left_trigger = self._get_axis_value('left_trigger')
        right_trigger = self._get_axis_value('right_trigger')

        # Trigger threshold for considering the trigger as pressed
        trigger_threshold = 0.5
        state=self._current_hand_state
        if right_trigger > trigger_threshold:
            with self._hand_state_lock:
                self._current_hand_state = 2
                state=self._current_hand_state
            logging.info("Hand state set to: 2 (bottle grasp)")

        if left_trigger > trigger_threshold:
            with self._hand_state_lock:
                self._current_hand_state = 6
                state=self._current_hand_state
            logging.info("Hand state set to: 6 (open)")
        self._current_hand_state=0
        return state

    def get_hand_state(self) -> int:
        """Get current hand state (1-6) and reset to 0 after reading.

        Returns:
            int: Hand grasp type (1-6), or 0 if no change
                1: move_thumb - 移动大拇指
                2: bottle - 抓取瓶子
                3: biscuit_box - 饼干盒
                4: non_inflatable_snack_bags - 无充气的包装袋
                5: inflatable_snack_bag - 充气的包装袋
                6: open - 打开手指
        """
        with self._hand_state_lock:
            state = self._current_hand_state
            self._current_hand_state = 0  # Reset after reading
        return state

    def _apply_deadzone(self, value: float) -> float:
        """Apply deadzone filter."""
        return value if abs(value) > self.deadzone else 0.0

    def _get_axis_value(self, axis_name: str) -> float:
        """Get axis value with deadzone."""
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
        """Get D-pad value."""
        if hat_name not in self.hat_map:
            return (0, 0)

        hat_index = self.hat_map[hat_name]
        if hat_index >= self.joystick.get_numhats():
            return (0, 0)

        return self.joystick.get_hat(hat_index)

    def get_info(self) -> dict[str, Any]:
        """Get current info from the controller."""
        info = {
            "movement_speed": self.movement_speeds[self.movement_speed_index],
            "go_home_triggered": self.go_home_triggered,
        }
        # 读取后重置 go_home_triggered，避免重复触发
        self.go_home_triggered = False
        return info

    def should_intervene(self) -> bool:
        """Check if intervention is active (LB+RB pressed)."""
        return getattr(self, 'intervention_flag', False)

    def get_episode_end_status(self):
        """Get episode end status."""
        return None

    # TODO: Add MiracleRobot-specific button functions here
    # For example:
    # - X button: Switch control mode
    # - Y button: Emergency stop
    # - A button: Record waypoint
