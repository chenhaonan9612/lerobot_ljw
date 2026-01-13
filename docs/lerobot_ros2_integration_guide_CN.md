# LeRobot ROS2 集成指南

## 概述

LeRobot 中的 ROS2 集成采用了**嵌入式节点模式**，而非传统的 ROS2 包开发模式。这意味着：

- **不需要**使用 `ros2 pkg create` 创建标准 ROS2 包
- **不需要**编写 `package.xml`、`setup.py`、`setup.cfg` 等 ROS2 构建文件
- **只需要**在 Python 代码中直接使用 `rclpy` 库创建节点即可

这种集成方式将 ROS2 作为一个通信中间件，LeRobot 作为主程序运行。

---

## 核心概念对比

| 传统 ROS2 包开发 | LeRobot ROS2 集成 |
|-----------------|-------------------|
| 需要 `ros2 pkg create` 创建包结构 | **不需要**，直接在 LeRobot 代码中集成 |
| 需要 `colcon build` 编译 | **不需要**，直接 `pip install` 或 `python xxx.py` |
| 必须遵循 ROS2 包目录规范 | 自由组织代码，ROS2 只作为通信层 |
| 入口通过 `entry_points` 声明 | 直接 `python your_script.py` 运行 |
| `source install/setup.bash` 后运行 | `source /opt/ros/<distro>/setup.bash` 即可 |

---

## 1. 前置准备

### 1.1 安装 ROS2

根据你的 Ubuntu 版本选择对应的 ROS2 发行版：

```bash
# Ubuntu 22.04 -> ROS2 Humble
sudo apt install ros-humble-desktop

# Ubuntu 24.04 -> ROS2 Jazzy
sudo apt install ros-jazzy-desktop
```

### 1.2 安装 Python 的 rclpy

```bash
# Humble
pip install rclpy

# 或使用系统包
sudo apt install ros-humble-rclpy
```

### 1.3 环境变量

每个终端运行前先加载：

```bash
source /opt/ros/<distro>/setup.bash  # 示例: source /opt/ros/jazzy/setup.bash
```

推荐设置（多机通信时必需）：

```bash
export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

---

## 2. LeRobot 中的 ROS2 使用方式

### 2.1 基本模式：在 LeRobot Robot 类中嵌入 ROS2 节点

LeRobot 的 `TianRobotROS2` 类展示了如何将 ROS2 节点嵌入到机器人驱动中：

```python
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped
import threading

class MyROS2Robot:
    def __init__(self):
        # ROS2 相关
        self.ros2_initialized = False
        self.executor = None
        self.ros2_thread = None

        # 状态存储
        self.joint_positions = np.zeros(7)

    def connect(self):
        # 1. 初始化 ROS2（如果尚未初始化）
        if not rclpy.ok():
            rclpy.init()
            self.ros2_initialized = True

        # 2. 创建节点
        self.state_node = _StateSubscriberNode()
        self.control_node = _ControlPublisherNode()

        # 3. 创建执行器并添加节点
        self.executor = MultiThreadedExecutor(num_threads=2)
        self.executor.add_node(self.state_node)
        self.executor.add_node(self.control_node)

        # 4. 在单独线程中 spin（避免阻塞主线程）
        self.ros2_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.ros2_thread.start()

    def disconnect(self):
        # 清理资源
        if self.executor:
            self.executor.shutdown()
        if self.ros2_initialized:
            rclpy.shutdown()
```

### 2.2 订阅节点示例

```python
class _StateSubscriberNode(Node):
    """订阅机器人状态"""

    def __init__(self):
        super().__init__("my_robot_state_subscriber")

        # 状态存储
        self.joint_positions = np.zeros(7)
        self.ee_pose = np.zeros(7)  # x,y,z,qx,qy,qz,qw

        # QoS 配置（传感器数据常用 BEST_EFFORT）
        qos_profile = rclpy.qos.QoSProfile(
            depth=10,
            reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT,
        )

        # 创建订阅者
        self.joint_sub = self.create_subscription(
            JointState,
            "/robot/joint_states",
            self._joint_callback,
            qos_profile,
        )

        self.pose_sub = self.create_subscription(
            PoseStamped,
            "/robot/ee_pose",
            self._pose_callback,
            qos_profile,
        )

    def _joint_callback(self, msg: JointState):
        self.joint_positions = np.array(msg.position, dtype=np.float32)

    def _pose_callback(self, msg: PoseStamped):
        p = msg.pose.position
        q = msg.pose.orientation
        self.ee_pose = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w])
```

### 2.3 发布节点示例

```python
class _ControlPublisherNode(Node):
    """发布机器人控制命令"""

    def __init__(self):
        super().__init__("my_robot_command_publisher")

        # 创建发布者
        self.joint_cmd_pub = self.create_publisher(
            JointState,
            "/robot/joint_command",
            10,
        )

        self.pose_cmd_pub = self.create_publisher(
            PoseStamped,
            "/robot/pose_command",
            10,
        )

    def publish_joint_command(self, positions: np.ndarray):
        """发布关节角度命令"""
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.position = positions.tolist()
        self.joint_cmd_pub.publish(msg)

    def publish_pose_command(self, ee_pose: np.ndarray):
        """发布末端位姿命令"""
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.pose.position.x = ee_pose[0]
        msg.pose.position.y = ee_pose[1]
        msg.pose.position.z = ee_pose[2]
        msg.pose.orientation.x = ee_pose[3]
        msg.pose.orientation.y = ee_pose[4]
        msg.pose.orientation.z = ee_pose[5]
        msg.pose.orientation.w = ee_pose[6]
        self.pose_cmd_pub.publish(msg)
```

---

## 3. 使用示例

### 3.1 直接运行 LeRobot 示例

```bash
# 1. 加载 ROS2 环境
source /opt/ros/jazzy/setup.bash

# 2. 确保 ROS2 机器人节点正在运行（如 TianRobot 的 ROS2 bridge）
# 这通常由机器人厂商提供，例如在另一个终端：
# ros2 launch tian_robot_bringup robot.launch.py

# 3. 直接运行 LeRobot 脚本
python examples/gamepad_to_ros2/record.py --arm right_arm --control_mode pose
```

### 3.2 创建自己的 ROS2 集成脚本

```python
#!/usr/bin/env python
"""
简单的 ROS2 机器人控制示例
不需要创建 ROS2 包，直接运行即可
"""

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import JointState
import threading
import time

class SimpleRobotController:
    def __init__(self):
        self.ros2_initialized = False
        self.executor = None
        self.ros2_thread = None
        self.state_node = None
        self.control_node = None
        self.current_joints = np.zeros(7)

    def connect(self):
        if not rclpy.ok():
            rclpy.init()
            self.ros2_initialized = True

        # 创建状态订阅节点
        self.state_node = Node("simple_state_sub")
        self.state_node.joint_positions = np.zeros(7)

        qos = rclpy.qos.QoSProfile(
            depth=10,
            reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT,
        )

        self.state_node.create_subscription(
            JointState,
            "/robot/joint_states",
            lambda msg: setattr(self.state_node, 'joint_positions',
                               np.array(msg.position, dtype=np.float32)),
            qos,
        )

        # 创建控制发布节点
        self.control_node = Node("simple_command_pub")
        self.control_node.joint_pub = self.control_node.create_publisher(
            JointState, "/robot/joint_command", 10
        )

        # 启动 spin
        self.executor = MultiThreadedExecutor(num_threads=2)
        self.executor.add_node(self.state_node)
        self.executor.add_node(self.control_node)

        self.ros2_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.ros2_thread.start()

        print("Connected to ROS2")

    def get_state(self):
        """获取当前关节状态"""
        return self.state_node.joint_positions.copy()

    def send_command(self, positions):
        """发送关节命令"""
        msg = JointState()
        msg.header.stamp = self.control_node.get_clock().now().to_msg()
        msg.position = positions.tolist()
        self.control_node.joint_pub.publish(msg)

    def disconnect(self):
        if self.executor:
            self.executor.shutdown()
        if self.ros2_initialized:
            rclpy.shutdown()
        print("Disconnected from ROS2")


def main():
    # 加载 ROS2 环境（如果在 shell 中已加载，这里不需要）

    controller = SimpleRobotController()
    controller.connect()

    try:
        # 简单的控制循环
        for i in range(100):
            state = controller.get_state()
            print(f"Step {i}: joints = {state[:3]}")  # 打印前3个关节

            # 发送一个小增量命令
            new_state = state.copy()
            new_state[0] += 0.01  # 第一个关节增加 0.01 弧度
            controller.send_command(new_state)

            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nStopping...")

    finally:
        controller.disconnect()


if __name__ == "__main__":
    main()
```

运行方式：

```bash
# 加载 ROS2 环境
source /opt/ros/jazzy/setup.bash

# 直接运行（不需要 ros2 run，不需要 colcon build）
python my_ros2_robot.py
```

---

## 4. 调试技巧

### 4.1 检查 ROS2 话题

```bash
# 列出所有话题
ros2 topic list

# 查看话题信息
ros2 topic info /robot/joint_states

# 实时查看话题数据
ros2 topic echo /robot/joint_states

# 查看消息类型定义
ros2 interface show sensor_msgs/msg/JointState
```

### 4.2 手动发布测试消息

```bash
# 发布关节命令
ros2 topic pub /robot/joint_command sensor_msgs/msg/JointState "{position: [0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]}"
```

### 4.3 常见问题

| 问题 | 解决方案 |
|------|----------|
| 找不到话题/节点 | `ros2 daemon stop && ros2 daemon start` |
| 多机通信不通 | 检查防火墙，确保 `ROS_DOMAIN_ID` 一致 |
| QoS 不匹配 | 订阅/发布使用相同的 QoS Profile |

---

## 5. 与 LeRobot 框架集成

如果你的机器人使用 ROS2 通信，可以参考 `TianRobotROS2` 的实现方式：

1. 继承 `lerobot.robots.robot.Robot` 基类
2. 在 `connect()` 中初始化 ROS2 节点
3. 在 `get_observation()` 中从 ROS2 话题读取状态
4. 在 `send_action()` 中向 ROS2 话题发送命令
5. 在 `disconnect()` 中清理 ROS2 资源

```python
from lerobot.robots.robot import Robot

class MyROS2Robot(Robot):
    def __init__(self, config):
        super().__init__(config)
        self.ros2_initialized = False
        self.executor = None
        self.ros2_thread = None

    def connect(self, calibrate: bool = True):
        if not rclpy.ok():
            rclpy.init()
            self.ros2_initialized = True

        # 创建订阅和发布节点
        # ...

        # 启动 spin 线程
        self.executor = MultiThreadedExecutor()
        self.executor.add_node(self.state_node)
        self.ros2_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.ros2_thread.start()

    def disconnect(self):
        # 清理 ROS2 资源
        if self.executor:
            self.executor.shutdown()
        if self.ros2_initialized:
            rclpy.shutdown()
```

---

## 6. 总结

**关键要点：**

1. LeRobot 中的 ROS2 集成采用**嵌入式节点**模式，不需要创建标准 ROS2 包
2. 直接在 Python 代码中使用 `rclpy` 库即可
3. 运行前只需 `source /opt/ros/<distro>/setup.bash`
4. 脚本直接用 `python xxx.py` 运行，无需 `ros2 run` 或 `colcon build`

**什么时候需要 `ros2 pkg create`：**
- 需要开发独立的 ROS2 节点供其他系统使用时
- 需要使用 ROS2 launch 系统时
- 需要发布到 ROS2 生态供他人使用时

**什么时候不需要：**
- 只在 LeRobot 框架内使用 ROS2 作为通信层
- LeRobot 作为主程序控制流程时
- 快速原型开发时
