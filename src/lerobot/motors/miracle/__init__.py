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

from enum import IntEnum

from .miracle import MiracleMotorsBus
from .tables import MIRACLE_SPECS, MOTOR_NAMES, get_joint_names, get_hand_joint_names, MIRACLE_ZERO_POSE, MIRACLE_ZERO_POSE_RIGHT_4Q, MIRACLE_ZERO_POSE_LEFT_4Q,MIRACLE_SUCCESS_POSE_RIGHT_4Q,MIRACLE_SUCCESS_POSE_LEFT_4Q
from .ros2_topic_manager import ROS2TopicManager
from .ros2_direct_manager import ROS2DirectManager


class HandGraspType(IntEnum):
    """灵巧手抓取类型枚举"""
    NONE = 0                # 无操作
    MOVE_THUMB = 1          # 移动大拇指，抓取充气包装袋的预备动作
    BOTTLE = 2              # 抓取瓶子
    BISCUIT_BOX = 3         # 饼干盒
    NON_INFLATABLE_BAG = 4  # 无充气的包装袋
    INFLATABLE_BAG = 5      # 充气的包装袋
    OPEN = 6                # 打开手指


GRASP_TYPE_NAMES = {
    HandGraspType.MOVE_THUMB: "move_thumb",
    HandGraspType.BOTTLE: "bottle",
    HandGraspType.BISCUIT_BOX: "biscuit_box",
    HandGraspType.NON_INFLATABLE_BAG: "non_inflatable_snack_bags",
    HandGraspType.INFLATABLE_BAG: "inflatable_snack_bag",
    HandGraspType.OPEN: "open",
}


__all__ = [
    "MiracleMotorsBus",
    "MIRACLE_SPECS",
    "MOTOR_NAMES",
    "get_joint_names",
    "MIRACLE_ZERO_POSE",
    "HandGraspType",
    "GRASP_TYPE_NAMES",
    "MIRACLE_ZERO_POSE_RIGHT_4Q",
    "MIRACLE_ZERO_POSE_LEFT_4Q",
    "MIRACLE_SUCCESS_POSE_RIGHT_4Q",
    "MIRACLE_SUCCESS_POSE_LEFT_4Q",
    "ROS2TopicManager",
    "ROS2DirectManager",
]
