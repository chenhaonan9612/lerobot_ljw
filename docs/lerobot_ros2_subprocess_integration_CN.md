# LeRobot ROS2 跨版本 Python 集成指南

## 问题背景

- **LeRobot 环境**: Python 3.10（假设在 `~/lerobot_env`）
- **ROS2 环境**: Python 3.12（系统 ROS2 安装，如 Humble/Jazzy）
- **冲突**: 无法在同一个 Python 进程中同时使用两个版本的 Python

## 解决方案：Subprocess 模式

使用独立进程通信的方式，让 LeRobot（Python 3.10）与 ROS2 节点（Python 3.12）通过 **进程间通信（IPC）** 交换数据。

---

## 1. 架构设计

```
┌─────────────────────────────────────────────────────────────────┐
│                         LeRobot 主进程                          │
│                      (Python 3.10 环境)                         │
│                                                                   │
│  ┌──────────────┐          ┌──────────────┐                    │
│  │ TianRobotROS2│ ────────▶ │ Subprocess   │                    │
│  │   (Robot类)  │          │   Manager    │                    │
│  └──────────────┘          └──────┬───────┘                    │
│                                     │                            │
└─────────────────────────────────────┼────────────────────────────┘
                                      │
                    ┌─────────────────┴─────────────────┐
                    │      stdin/stdout 通信管道         │
                    └─────────────────┬─────────────────┘
                                      │
┌─────────────────────────────────────┼────────────────────────────┐
│                         ROS2 子进程                           │
│                      (Python 3.12 环境)                        │
│                                                                   │
│  ┌──────────────┐          ┌──────────────┐                    │
│  │ ROS2 节点     │ ◀──────── │   桥接层      │                    │
│  │ (订阅/发布)   │          │  (JSON协议)   │                    │
│  └──────────────┘          └───────────────┘                    │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. 实现方案

### 2.1 ROS2 桥接节点（独立进程）

创建一个纯 ROS2 节点，运行在 ROS2 的 Python 环境中：

```python
#!/usr/bin/env python3
"""
ros2_bridge_node.py

独立的 ROS2 桥接节点，运行在 ROS2 Python 环境中
通过 stdin/stdout 与 LeRobot 主进程通信

运行方式（在 ROS2 环境中）:
    source /opt/ros/jazzy/setup.bash
    python3 ros2_bridge_node.py
"""

import json
import sys
import threading
import time
from typing import Any

import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import JointState
from geometry_msgs.msg import PoseStamped
import numpy as np


class ROS2BridgeNode(Node):
    """ROS2 桥接节点 - 订阅状态并转发命令"""

    # 默认话题配置
    JOINT_STATE_TOPIC = "/right_arm/teleoperation/cur_joint_states"
    POSE_STATE_TOPIC = "/right_arm/teleoperation/cur_pose"
    JOINT_CMD_TOPIC = "/right_arm/teleoperate_joint_states"
    POSE_CMD_TOPIC = "/right_arm/teleoperate_pose"

    def __init__(self, config: dict[str, Any] = None):
        super().__init__("lerobot_ros2_bridge")

        config = config or {}
        self.arm_namespace = config.get("arm_namespace", "right_arm")

        # 更新话题名称
        self.JOINT_STATE_TOPIC = f"/{self.arm_namespace}/teleoperation/cur_joint_states"
        self.POSE_STATE_TOPIC = f"/{self.arm_namespace}/teleoperation/cur_pose"
        self.JOINT_CMD_TOPIC = f"/{self.arm_namespace}/teleoperate_joint_states"
        self.POSE_CMD_TOPIC = f"/{self.arm_namespace}/teleoperate_pose"

        # 状态缓存
        self.joint_positions = np.zeros(7, dtype=np.float32)
        self.ee_pose = np.zeros(7, dtype=np.float32)  # x,y,z,qx,qy,qz,qw
        self.state_lock = threading.Lock()

        # QoS 配置
        qos_profile = rclpy.qos.QoSProfile(
            depth=10,
            reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT,
        )

        # 创建订阅者 - 接收机器人状态
        self.joint_state_sub = self.create_subscription(
            JointState,
            self.JOINT_STATE_TOPIC,
            self._joint_state_callback,
            qos_profile,
        )
        self.get_logger().info(f"Subscribed to {self.JOINT_STATE_TOPIC}")

        self.pose_state_sub = self.create_subscription(
            PoseStamped,
            self.POSE_STATE_TOPIC,
            self._pose_state_callback,
            qos_profile,
        )
        self.get_logger().info(f"Subscribed to {self.POSE_STATE_TOPIC}")

        # 创建发布者 - 发送控制命令
        self.joint_cmd_pub = self.create_publisher(
            JointState,
            self.JOINT_CMD_TOPIC,
            10,
        )
        self.get_logger().info(f"Publishing to {self.JOINT_CMD_TOPIC}")

        self.pose_cmd_pub = self.create_publisher(
            PoseStamped,
            self.POSE_CMD_TOPIC,
            10,
        )
        self.get_logger().info(f"Publishing to {self.POSE_CMD_TOPIC}")

        # 关节名称
        self.joint_names = [
            "joint_1", "joint_2", "joint_3", "joint_4",
            "joint_5", "joint_6", "gripper"
        ]

        # 运行标志
        self.running = True

    def _joint_state_callback(self, msg: JointState):
        with self.state_lock:
            if len(msg.position) >= 7:
                self.joint_positions = np.array(msg.position[:7], dtype=np.float32)

    def _pose_state_callback(self, msg: PoseStamped):
        with self.state_lock:
            p = msg.pose.position
            q = msg.pose.orientation
            self.ee_pose = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w], dtype=np.float32)

    def get_state(self) -> dict:
        """获取当前状态（线程安全）"""
        with self.state_lock:
            return {
                "joint_positions": self.joint_positions.tolist(),
                "ee_pose": self.ee_pose.tolist(),
            }

    def send_joint_command(self, positions: list[float]):
        """发送关节角度命令"""
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names
        msg.position = positions
        self.joint_cmd_pub.publish(msg)

    def send_pose_command(self, ee_pose: list[float]):
        """发送末端位姿命令"""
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


def main():
    """主循环 - 通过 stdin/stdout 与 LeRobot 通信"""

    # 初始化 ROS2
    rclpy.init()

    # 从命令行参数获取配置
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="right_arm", help="Arm namespace")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = parser.parse_args()

    # 创建桥接节点
    bridge_node = ROS2BridgeNode({"arm_namespace": args.arm})

    # 创建执行器
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(bridge_node)

    # 在单独线程中运行 ROS2 spin
    def spin_loop():
        try:
            executor.spin()
        except Exception as e:
            print(f"ERROR: ROS2 spin error: {e}", file=sys.stderr)

    spin_thread = threading.Thread(target=spin_loop, daemon=True)
    spin_thread.start()

    # 协议: 每行一个 JSON 命令
    # 命令格式:
    #   {"type": "get_state"} -> 返回当前状态
    #   {"type": "joint_cmd", "positions": [...]} -> 发送关节命令
    #   {"type": "pose_cmd", "ee_pose": [...]} -> 发送位姿命令
    #   {"type": "ping"} -> 返回 {"type": "pong"}

    bridge_node.get_logger().info("Bridge node ready, waiting for commands...")

    try:
        for line in sys.stdin:
            if not bridge_node.running:
                break

            line = line.strip()
            if not line:
                continue

            try:
                command = json.loads(line)
                cmd_type = command.get("type")

                if cmd_type == "get_state":
                    # 返回当前状态
                    state = bridge_node.get_state()
                    print(json.dumps({"type": "state", "data": state}), flush=True)

                elif cmd_type == "joint_cmd":
                    # 发送关节命令
                    positions = command.get("positions", [])
                    bridge_node.send_joint_command(positions)
                    print(json.dumps({"type": "ok", "cmd": "joint_cmd"}), flush=True)

                elif cmd_type == "pose_cmd":
                    # 发送位姿命令
                    ee_pose = command.get("ee_pose", [])
                    bridge_node.send_pose_command(ee_pose)
                    print(json.dumps({"type": "ok", "cmd": "pose_cmd"}), flush=True)

                elif cmd_type == "ping":
                    print(json.dumps({"type": "pong"}), flush=True)

                elif cmd_type == "shutdown":
                    bridge_node.get_logger().info("Shutdown command received")
                    break

                else:
                    print(json.dumps({"type": "error", "message": f"Unknown command: {cmd_type}"}), flush=True)

            except json.JSONDecodeError as e:
                print(json.dumps({"type": "error", "message": f"JSON decode error: {e}"}), flush=True)
            except Exception as e:
                print(json.dumps({"type": "error", "message": str(e)}), flush=True)

    except KeyboardInterrupt:
        pass

    finally:
        bridge_node.running = False
        executor.shutdown()
        rclpy.shutdown()
        bridge_node.get_logger().info("Bridge node shutdown complete")


if __name__ == "__main__":
    main()
```

### 2.2 LeRobot 端的进程管理器

在 LeRobot 环境中创建一个进程管理器：

```python
#!/usr/bin/env python3
"""
ros2_subprocess_manager.py

LeRobot 端的 ROS2 子进程管理器
运行在 LeRobot 的 Python 环境中
"""

import json
import subprocess
import threading
import time
from typing import Any
from pathlib import Path
import numpy as np


class ROS2SubprocessManager:
    """
    通过 subprocess 管理 ROS2 桥接节点

    使用场景：
    - LeRobot 使用 Python 3.10
    - ROS2 需要 Python 3.12
    - 通过独立进程和 stdin/stdout 通信
    """

    def __init__(
        self,
        bridge_script: str | Path,
        arm_namespace: str = "right_arm",
        ros2_setup_path: str = "/opt/ros/jazzy/setup.bash",
        python_cmd: str = "python3",
    ):
        """
        Args:
            bridge_script: ROS2 桥接节点脚本路径
            arm_namespace: 机械臂命名空间
            ros2_setup_path: ROS2 环境脚本路径
            python_cmd: ROS2 环境的 Python 命令（可能是 python3.12）
        """
        self.bridge_script = Path(bridge_script)
        self.arm_namespace = arm_namespace
        self.ros2_setup_path = ros2_setup_path
        self.python_cmd = python_cmd

        self.process: subprocess.Popen | None = None
        self.read_thread: threading.Thread | None = None
        self.state_cache = {"joint_positions": [0.0] * 7, "ee_pose": [0.0] * 7}
        self.state_lock = threading.Lock()
        self.running = False

    def start(self) -> bool:
        """启动 ROS2 桥接进程"""
        if self.process is not None and self.process.poll() is None:
            print("ROS2 bridge process already running")
            return True

        # 启动命令：source ROS2 环境，然后运行桥接脚本
        cmd = f"""
        source {self.ros2_setup_path} && \
        {self.python_cmd} {self.bridge_script} --arm {self.arm_namespace}
        """

        self.process = subprocess.Popen(
            cmd,
            shell=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,  # 行缓冲
        )

        # 启动读取线程
        self.running = True
        self.read_thread = threading.Thread(target=self._read_loop, daemon=True)
        self.read_thread.start()

        # 等待进程启动并测试连接
        for _ in range(50):  # 5 秒超时
            try:
                response = self._send_command({"type": "ping"})
                if response and response.get("type") == "pong":
                    print("ROS2 bridge process started successfully")
                    return True
            except Exception:
                pass
            time.sleep(0.1)

        self.stop()
        raise RuntimeError("Failed to start ROS2 bridge process")

    def stop(self):
        """停止 ROS2 桥接进程"""
        self.running = False

        if self.process:
            try:
                self._send_command({"type": "shutdown"}, timeout=1.0)
            except Exception:
                pass

            try:
                self.process.terminate()
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()

            self.process = None

        if self.read_thread:
            self.read_thread.join(timeout=2)
            self.read_thread = None

        print("ROS2 bridge process stopped")

    def _read_loop(self):
        """读取子进程输出的线程"""
        try:
            while self.running and self.process and self.process.poll() is None:
                line = self.process.stdout.readline()
                if not line:
                    break

                line = line.strip()
                if not line:
                    continue

                try:
                    response = json.loads(line)
                    resp_type = response.get("type")

                    if resp_type == "state":
                        # 更新状态缓存
                        with self.state_lock:
                            self.state_cache = response.get("data", self.state_cache)

                    elif resp_type == "error":
                        print(f"ROS2 bridge error: {response.get('message')}", file=__import__("sys").stderr)

                except json.JSONDecodeError:
                    print(f"Invalid JSON from bridge: {line}", file=__import__("sys").stderr)

        except Exception as e:
            print(f"Read loop error: {e}", file=__import__("sys").stderr)

    def _send_command(self, command: dict, timeout: float = 5.0) -> dict | None:
        """发送命令到桥接进程"""
        if not self.process or self.process.poll() is not None:
            raise RuntimeError("ROS2 bridge process not running")

        try:
            cmd_str = json.dumps(command) + "\n"
            self.process.stdin.write(cmd_str)
            self.process.stdin.flush()

            # 简单同步响应（对于 ping 等命令）
            # 对于 get_state，我们直接读取缓存
            if command.get("type") == "ping":
                start = time.time()
                while time.time() - start < timeout:
                    line = self.process.stdout.readline()
                    if line:
                        try:
                            resp = json.loads(line.strip())
                            if resp.get("type") == "pong":
                                return resp
                        except json.JSONDecodeError:
                            pass
                return None

            return {"type": "ok"}

        except Exception as e:
            raise RuntimeError(f"Failed to send command: {e}")

    def get_state(self) -> dict:
        """获取当前机器人状态（从缓存读取，避免频繁通信）"""
        with self.state_lock:
            return {
                "joint_positions": np.array(self.state_cache["joint_positions"], dtype=np.float32),
                "ee_pose": np.array(self.state_cache["ee_pose"], dtype=np.float32),
            }

    def send_joint_command(self, positions: np.ndarray | list[float]):
        """发送关节角度命令"""
        if isinstance(positions, np.ndarray):
            positions = positions.tolist()
        self._send_command({"type": "joint_cmd", "positions": positions})

    def send_pose_command(self, ee_pose: np.ndarray | list[float]):
        """发送末端位姿命令"""
        if isinstance(ee_pose, np.ndarray):
            ee_pose = ee_pose.tolist()
        self._send_command({"type": "pose_cmd", "ee_pose": ee_pose})

    def is_alive(self) -> bool:
        """检查桥接进程是否存活"""
        return self.process is not None and self.process.poll() is None


# 使用示例
if __name__ == "__main__":
    import sys

    manager = ROS2SubprocessManager(
        bridge_script="./ros2_bridge_node.py",
        arm_namespace="right_arm",
        ros2_setup_path="/opt/ros/jazzy/setup.bash",
        python_cmd="python3",  # 或 python3.12，取决于系统
    )

    try:
        print("Starting ROS2 bridge...")
        manager.start()

        print("\nTesting communication...")
        for i in range(10):
            state = manager.get_state()
            print(f"Step {i}: joints = {state['joint_positions'][:3]}")

            # 发送测试命令
            new_pos = state['joint_positions'].copy()
            new_pos[0] += 0.01
            manager.send_joint_command(new_pos)

            time.sleep(0.5)

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)

    finally:
        manager.stop()
```

### 2.3 集成到 LeRobot Robot 类

```python
#!/usr/bin/env python3
"""
在 LeRobot Robot 类中使用 ROS2 Subprocess 管理器
"""

from lerobot.robots.robot import Robot
from lerobot.robots.config import RobotConfig
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import logging

# 假设 ros2_subprocess_manager 在可导入路径
# from lerobot.robots.utils.ros2_subprocess_manager import ROS2SubprocessManager

logger = logging.getLogger(__name__)


@dataclass
class TianRobotROS2SubprocessConfig(RobotConfig):
    """ROS2 Subprocess 模式的配置"""

    arm_namespace: str = "right_arm"
    control_mode: str = "pose"  # "joint" or "pose"

    # ROS2 环境配置
    ros2_setup_path: str = "/opt/ros/jazzy/setup.bash"
    ros2_python_cmd: str = "python3"

    # 桥接脚本路径（建议放在项目目录中）
    bridge_script_path: str = "./scripts/ros2_bridge_node.py"


class TianRobotROS2Subprocess(Robot):
    """
    通过 subprocess 与 ROS2 通信的 TianRobot 驱动

    适用于 LeRobot Python 环境与 ROS2 Python 环境不兼容的场景
    """

    config_class = TianRobotROS2SubprocessConfig
    name = "tian_robot_ros2_subprocess"

    # 关节名称
    JOINT_NAMES = [
        "joint_1", "joint_2", "joint_3", "joint_4",
        "joint_5", "joint_6", "gripper"
    ]

    def __init__(self, config: TianRobotROS2SubprocessConfig):
        super().__init__(config)
        self.config = config

        # 导入 ROS2SubprocessManager（延迟导入，避免环境问题）
        from lerobot.robots.utils.ros2_subprocess_manager import ROS2SubprocessManager

        # 创建 ROS2 子进程管理器
        self.ros2_manager = ROS2SubprocessManager(
            bridge_script=config.bridge_script_path,
            arm_namespace=config.arm_namespace,
            ros2_setup_path=config.ros2_setup_path,
            python_cmd=config.ros2_python_cmd,
        )

        self.control_mode = config.control_mode

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {f"{motor}.pos": float for motor in self.JOINT_NAMES}

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        if self.control_mode == "pose":
            ee_ft = {
                "ee_pos.x": float, "ee_pos.y": float, "ee_pos.z": float,
                "ee_quat.x": float, "ee_quat.y": float, "ee_quat.z": float, "ee_quat.w": float,
            }
            return {**self._motors_ft, **ee_ft}
        return self._motors_ft

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    def connect(self, calibrate: bool = True):
        """连接到 ROS2 桥接进程"""
        logger.info(f"Starting ROS2 bridge process...")
        self.ros2_manager.start()
        logger.info(f"{self} connected via ROS2 subprocess bridge.")

    def disconnect(self):
        """断开连接"""
        self.ros2_manager.stop()
        logger.info(f"{self} disconnected.")

    @property
    def is_connected(self) -> bool:
        return self.ros2_manager.is_alive()

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self):
        logger.info(f"{self} calibration handled by ROS2 bridge")

    def reset(self):
        pass

    def get_observation(self) -> dict[str, any]:
        """从 ROS2 获取观测"""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        state = self.ros2_manager.get_state()
        obs = {}

        # 关节位置
        for i, name in enumerate(self.JOINT_NAMES):
            obs[f"{name}.pos"] = float(state["joint_positions"][i])

        # 末端位姿（pose 模式）
        if self.control_mode == "pose":
            ee = state["ee_pose"]
            obs["ee_pos.x"] = float(ee[0])
            obs["ee_pos.y"] = float(ee[1])
            obs["ee_pos.z"] = float(ee[2])
            obs["ee_quat.x"] = float(ee[3])
            obs["ee_quat.y"] = float(ee[4])
            obs["ee_quat.z"] = float(ee[5])
            obs["ee_quat.w"] = float(ee[6])

        return obs

    def send_action(self, action: dict[str, any]) -> dict[str, any]:
        """发送动作到 ROS2"""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        if self.control_mode == "pose":
            # Pose 模式
            if all(k in action for k in ["ee_pos.x", "ee_pos.y", "ee_pos.z",
                                         "ee_quat.x", "ee_quat.y", "ee_quat.z", "ee_quat.w"]):
                ee_pose = [
                    action["ee_pos.x"], action["ee_pos.y"], action["ee_pos.z"],
                    action["ee_quat.x"], action["ee_quat.y"], action["ee_quat.z"], action["ee_quat.w"]
                ]
                self.ros2_manager.send_pose_command(ee_pose)
                return action

        # Joint 模式（或 fallback）
        positions = np.zeros(len(self.JOINT_NAMES))
        for i, name in enumerate(self.JOINT_NAMES):
            if f"{name}.pos" in action:
                positions[i] = action[f"{name}.pos"]

        self.ros2_manager.send_joint_command(positions)
        return {f"{name}.pos": float(positions[i]) for i, name in enumerate(self.JOINT_NAMES)}
```

---

## 3. 部署步骤

### 3.1 目录结构

```
lerobotpiper/
├── scripts/
│   └── ros2_bridge_node.py      # ROS2 桥接节点（独立脚本）
├── src/lerobot/robots/
│   ├── utils/
│   │   └── ros2_subprocess_manager.py   # 子进程管理器
│   └── tian_robot_ros2_subprocess/      # 新的 Robot 类
│       ├── __init__.py
│       ├── config.py
│       └── robot.py
```

### 3.2 运行流程

```bash
# 终端 1: 启动机器人的 ROS2 接口（厂商提供）
source /opt/ros/jazzy/setup.bash
ros2 launch tian_robot_bringup robot.launch.py

# 终端 2: 运行 LeRobot（使用 subprocess 模式）
conda activate lerobot_env  # Python 3.10
export PYTHONPATH="/path/to/lerobotpiper:$PYTHONPATH"
python examples/gamepad_to_ros2/record.py --arm right_arm --use_subprocess
```

---

## 4. 替代方案对比

| 方案 | 优点 | 缺点 |
|------|------|------|
| **Subprocess + stdin/stdout** | 实现简单，无外部依赖 | 需要额外进程，JSON 序列化开销 |
| **ZeroMQ/Redis** | 高性能，支持多对多 | 需要额外依赖 |
| **ROS2 TCP** | 标准 ROS2 通信 | 需要配置 ROS2 跨机器通信 |
| **共享内存** | 最低延迟 | 实现复杂，跨进程同步困难 |

### 4.1 ZeroMQ 方案（可选升级）

当性能成为瓶颈时，可以考虑使用 ZeroMQ：

```python
# 桥接节点使用 ZeroMQ PUB/SUB
import zmq

context = zmq.Context()
socket = context.socket(zmq.PUB)
socket.bind("tcp://*:5555")

# 发布状态
socket.send_json({"type": "state", "data": state})
```

```python
# LeRobot 端订阅
socket = context.socket(zmq.SUB)
socket.connect("tcp://localhost:5555")
socket.setsockopt_string(zmq.SUBSCRIBE, "")
```

---

## 5. 调试

### 5.1 测试桥接节点

```bash
# 单独测试桥接节点
source /opt/ros/jazzy/setup.bash
python3 scripts/ros2_bridge_node.py --arm right_arm --verbose

# 在另一个终端手动测试
echo '{"type": "ping"}' | python3 scripts/ros2_bridge_node.py --arm right_arm
```

### 5.2 检查进程状态

```bash
# 查看桥接进程是否运行
ps aux | grep ros2_bridge

# 查看 ROS2 话题
ros2 topic list
ros2 topic echo /right_arm/teleoperation/cur_joint_states
```

---

## 6. 总结

使用 **Subprocess + stdin/stdout** 模式的优势：

1. **环境隔离**: LeRobot 和 ROS2 使用各自的 Python 环境
2. **简单可靠**: 使用标准输入输出，无需额外依赖
3. **易于调试**: 可以单独测试桥接节点
4. **稳定**: 即使桥接进程崩溃，不会影响 LeRobot 主进程

**何时使用此方案：**
- LeRobot 和 ROS2 的 Python 版本不兼容
- 需要保持 LeRobot 环境的独立性
- 快速原型开发
