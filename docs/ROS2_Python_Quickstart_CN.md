# ROS 2 Python 集成速学手册

适用对象：ROS 2 初学者，Ubuntu 22.04（Humble）/24.04（Jazzy），希望用 Python 快速完成发布/订阅开发与常见调试。

## 0. 前置准备
- 在每个终端先加载环境：`source /opt/ros/<distro>/setup.bash`（示例：`source /opt/ros/jazzy/setup.bash`）。
- 推荐环境变量：`export ROS_DOMAIN_ID=0`、`export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`（同局域网机器保持一致）。

## 1. 先跑通官方 talker/listener
- 终端 A：`ros2 run demo_nodes_cpp talker` —— 启动发布者节点，发布字符串到 `/chatter`。
- 终端 B：`ros2 run demo_nodes_cpp listener` —— 启动订阅者节点，打印收到的 `/chatter` 消息。
能看到输出就说明基础通信正常。

## 2. ROS 2 常用命令速查（含释义）
- `ros2 run <包> <可执行>`：运行包内的节点。
- `ros2 topic list`：列出当前所有话题。
- `ros2 topic echo <topic>`：实时打印某话题的消息。
- `ros2 topic info <topic>`：查看话题类型、发布/订阅者数量。
- `ros2 topic pub <topic> <msg_type> "<yaml>"`：临时发布一条消息（调试用）。
- `ros2 node list` / `ros2 node info <node>`：查看节点列表、接口详情。
- `ros2 interface show <msg_type>`：查看消息字段定义，例如 `std_msgs/msg/String`。
- `ros2 pkg create --build-type ament_python <name>`：创建 Python 包骨架。
- `colcon build --packages-select <name>`：编译指定包。
- `ros2 daemon stop/start`：重启本机 ROS 发现守护进程，解决“找不到话题/节点”问题。
- `ros2 bag record/play <topic>`：录制或回放话题数据。

## 3. 创建一个 Python 发布/订阅包
> 以下示例包名为 `py_pubsub`，工作空间为 `~/ros2_py_ws`，如需自定义请同步修改路径。

```bash
# 1) 准备工作空间
mkdir -p ~/ros2_py_ws/src
cd ~/ros2_py_ws

# 2) 创建 Python 包骨架（含依赖）
ros2 pkg create --build-type ament_python py_pubsub --dependencies rclpy std_msgs
```

### 3.1 添加节点代码
- `py_pubsub/py_pubsub/talker.py`
```python
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class MinimalTalker(Node):
    def __init__(self):
        super().__init__("minimal_talker")
        self.publisher_ = self.create_publisher(String, "chatter", 10)
        self.timer = self.create_timer(0.5, self.publish_msg)
        self.count = 0

    def publish_msg(self):
        msg = String()
        msg.data = f"Hello ROS2! #{self.count}"
        self.publisher_.publish(msg)
        self.get_logger().info(f"Publish: {msg.data}")
        self.count += 1


def main():
    rclpy.init()
    node = MinimalTalker()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
```

- `py_pubsub/py_pubsub/listener.py`
```python
import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class MinimalListener(Node):
    def __init__(self):
        super().__init__("minimal_listener")
        self.subscription = self.create_subscription(String, "chatter", self.cb, 10)

    def cb(self, msg: String):
        self.get_logger().info(f"Receive: {msg.data}")


def main():
    rclpy.init()
    node = MinimalListener()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
```

### 3.2 声明入口（setup.py）
在 `py_pubsub/setup.py` 的 `entry_points` 中加入：
```python
entry_points={
    "console_scripts": [
        "talker = py_pubsub.talker:main",
        "listener = py_pubsub.listener:main",
    ],
},
```

## 4. 编译与运行
```bash
cd ~/ros2_py_ws
colcon build --packages-select py_pubsub
source install/setup.bash

# 终端 A
ros2 run py_pubsub talker
# 终端 B
ros2 run py_pubsub listener
```

## 5. 调试与常见操作
- 检查话题：`ros2 topic list` / `ros2 topic info chatter` / `ros2 topic echo chatter`
- 检查节点：`ros2 node list` / `ros2 node info /minimal_talker`
- 查看消息定义：`ros2 interface show std_msgs/msg/String`
- 录制/回放数据：`ros2 bag record /chatter`，`ros2 bag play <bag_dir>`
- 发现异常：`ros2 daemon stop && ros2 daemon start` 后重试；确认 `ROS_DOMAIN_ID`、`RMW_IMPLEMENTATION` 一致。

## 6. 进阶提示
- 多机通信：确保网络互通、UDP 多播未被阻断、防火墙开放 7400-7410 端口，`ROS_DOMAIN_ID` 与 `RMW_IMPLEMENTATION` 相同。
- 依赖管理：在 `package.xml` 与 `setup.cfg` 保持依赖一致；新增依赖后需重新 `colcon build`。
- 叠加工作区：在新工作区编译后 `source install/setup.bash`，此时会叠加覆盖上层 ROS 环境。

## 7. 一键生成示例脚本
仓库提供 `examples/ros2_python_quickstart.sh`，可自动创建 `~/ros2_py_ws`、生成上述节点并完成编译。使用方法：
```bash
chmod +x examples/ros2_python_quickstart.sh
./examples/ros2_python_quickstart.sh   # 可选参数：自定义工作区路径
```

---
如需将本手册内容对照 Jazzy/Humble 具体指令，可先参考仓库内 `ROS2_SETUP_TODO.md` 进行安装与环境配置。
