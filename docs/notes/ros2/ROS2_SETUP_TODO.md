# ROS 2 安装与配置手册（Ubuntu 24.04 → ROS 2 Jazzy）

本文档基于实际安装过程整理，包含完整的安装步骤、配置方法和常见问题解决方案。

---

## 目录

1. [系统要求](#1-系统要求)
2. [安装步骤](#2-安装步骤)
3. [环境配置](#3-环境配置)
4. [验证安装](#4-验证安装)
5. [同局域网通信配置](#5-同局域网通信配置)
6. [常见问题与解决方案](#6-常见问题与解决方案)
7. [本仓库 ROS 2 集成](#7-本仓库-ros-2-集成)

---

## 1. 系统要求

| 项目 | 要求 |
|------|------|
| 操作系统 | Ubuntu 24.04 LTS (Noble Numbat) |
| ROS 2 版本 | Jazzy Jalisco |
| 架构 | amd64 (x86_64) |

**版本对照表：**

| Ubuntu 版本 | ROS 2 版本 |
|-------------|------------|
| 24.04 (Noble) | Jazzy |
| 22.04 (Jammy) | Humble |

---

## 2. 安装步骤

### 2.1 先决条件

```bash
# 更新系统
sudo apt update && sudo apt upgrade -y

# 安装基础工具
sudo apt install -y curl gnupg lsb-release locales

# 设置 locale
sudo locale-gen en_US en_US.UTF-8
```

### 2.2 添加 ROS 2 软件源

```bash
# 创建密钥目录
sudo mkdir -p /etc/apt/keyrings

# 下载并添加 ROS 2 GPG 密钥
curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  | sudo tee /etc/apt/keyrings/ros-archive-keyring.gpg >/dev/null

# 添加 ROS 2 软件源
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/ros-archive-keyring.gpg] \
  http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
  | sudo tee /etc/apt/sources.list.d/ros2.list

# 更新软件包索引
sudo apt update
```

### 2.3 安装 ROS 2 Jazzy

```bash
# 安装桌面版（包含 ROS 2 核心、rclpy、RViz2 等常用工具）
sudo apt install -y ros-jazzy-desktop

# 安装开发工具（colcon 构建工具等）
sudo apt install -y ros-dev-tools

# 安装 CycloneDDS RMW 实现（推荐用于局域网通信）
sudo apt install -y ros-jazzy-rmw-cyclonedds-cpp
```

**安装说明：**
- `ros-jazzy-desktop`: 完整桌面环境，含 rclpy、RViz2、常用示例
- `ros-dev-tools`: 包含 colcon、rosdep 等开发工具
- `ros-jazzy-rmw-cyclonedds-cpp`: CycloneDDS 实现，更适合局域网多机通信

**可选精简安装：**
```bash
# 仅安装核心功能（不包含 GUI 工具）
sudo apt install -y ros-jazzy-ros-base
```

---

## 3. 环境配置

### 3.1 配置环境变量

将以下内容添加到 `~/.bashrc`：

```bash
# ROS 2 环境
source /opt/ros/jazzy/setup.bash

# 语言设置
export LANG=en_US.UTF-8

# ROS 域 ID（同局域网内所有机器必须一致）
export ROS_DOMAIN_ID=0

# RMW 实现（CycloneDDS 更适合局域网通信）
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

**一键配置命令：**

```bash
cat >> ~/.bashrc << 'EOF'
# ROS 2 Jazzy
source /opt/ros/jazzy/setup.bash
export LANG=en_US.UTF-8
export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
EOF

# 立即生效
source ~/.bashrc
```

### 3.2 环境变量说明

| 变量 | 说明 | 推荐值 |
|------|------|--------|
| `ROS_DOMAIN_ID` | ROS 域 ID，用于隔离不同 ROS 网络 | `0`（同局域网保持一致） |
| `RMW_IMPLEMENTATION` | RMW 实现选择 | `rmw_cyclonedds_cpp`（局域网更稳定） |
| `ROS_AUTOMATIC_DISCOVERY_RANGE` | 自动发现范围 | `SUBNET`（默认子网内） |

---

## 4. 验证安装

### 4.1 基础验证

```bash
# 检查 ROS 2 命令
ros2 --help

# 检查环境变量
env | grep ROS

# 检查可用话题（初始可能只有系统话题）
ros2 topic list
```

**预期输出：**
```
ROS_VERSION=2
ROS_PYTHON_VERSION=3
ROS_DISTRO=jazzy
ROS_DOMAIN_ID=0
RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

### 4.2 运行示例节点

```bash
# 终端 A：启动发布者
ros2 run demo_nodes_cpp talker

# 终端 B：启动订阅者
ros2 run demo_nodes_cpp listener
```

如果订阅者能收到发布者的消息，说明安装成功。

---

## 5. 同局域网通信配置

### 5.1 网络要求

| 要求 | 说明 |
|------|------|
| 网络连通 | 两台机器能互相 ping 通 |
| 防火墙 | 允许 UDP 多播（默认端口 7400-7410） |
| 域 ID | 所有机器 `ROS_DOMAIN_ID` 必须相同 |
| RMW 实现 | 建议使用 `rmw_cyclonedds_cpp` |

### 5.2 连通性测试

```bash
# 1. 互 ping 测试
ping <对方_IP>

# 2. 检查防火墙状态
sudo ufw status

# 3. 临时关闭防火墙测试（确认后再配置规则）
sudo ufw disable

# 4. 跨机通信测试
# 机器 A：
ros2 topic pub /net_test std_msgs/String "data: 'Hello from A'"

# 机器 B：
ros2 topic echo /net_test
# 应能看到 "Hello from A"
```

### 5.3 防火墙配置（可选）

如果需要启用防火墙，添加 ROS 2 规则：

```bash
# 允许 UDP 多播（CycloneDDS 默认范围）
sudo ufw allow from 224.0.0.0/4 to any port 7400:7410 proto udp

# 允许本地子网通信
sudo ufw allow from 192.168.0.0/16
sudo ufw allow from 10.0.0.0/8

# 启用防火墙
sudo ufw enable
```

---

## 6. 常见问题与解决方案

### 6.1 网络源问题

**问题：apt 更新失败，403 Forbidden 或连接超时**

```
E: 无法下载 http://archive.ubuntu.com/ubuntu/... 403 Forbidden
```

**解决方案：**

```bash
# 方案 1: 等待一段时间后重试
sudo apt update

# 方案 2: 切换到官方镜像源（如果使用第三方镜像失败）
sudo cp /etc/apt/sources.list.d/ubuntu.sources /etc/apt/sources.list.d/ubuntu.sources.bak
sudo tee /etc/apt/sources.list.d/ubuntu.sources << EOF
Types: deb
URIs: http://archive.ubuntu.com/ubuntu/
Suites: noble noble-updates noble-backports
Components: main restricted universe multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg

Types: deb
URIs: http://security.ubuntu.com/ubuntu/
Suites: noble-security
Components: main restricted universe multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg
EOF

sudo apt update
```

### 6.2 GPG 密钥问题

**问题：NO_PUBKEY 错误**

```
W: GPG 错误：http://packages.ros.org/ros2/ubuntu noble InRelease:
  由于没有公钥，无法验证下列签名： NO_PUBKEY F42ED6FBAB17C654
```

**解决方案：**

```bash
# 重新下载并安装 GPG 密钥
curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /tmp/ros.key
sudo cp /tmp/ros.key /etc/apt/keyrings/ros-archive-keyring.gpg
sudo apt update
```

### 6.3 RMW 实现加载失败

**问题：启动节点时报错**

```
Error getting RMW implementation identifier / RMW implementation not installed
expected identifier of 'rmw_cyclonedds_cpp'
failed to load shared library 'librmw_cyclonedds_cpp.so'
```

**解决方案：**

```bash
# 安装 CycloneDDS RMW 实现
sudo apt install -y ros-jazzy-rmw-cyclonedds-cpp

# 重新加载环境变量
source ~/.bashrc
```

### 6.4 多机无法发现对方

**问题：两台机器运行 ROS 2 节点但互相看不到**

**排查步骤：**

```bash
# 1. 检查 ROS_DOMAIN_ID 是否一致
# 机器 A 和 B 都执行：
env | grep ROS_DOMAIN_ID

# 2. 检查 RMW_IMPLEMENTATION 是否一致
env | grep RMW_IMPLEMENTATION

# 3. 测试网络连通性
ping <对方_IP>

# 4. 检查防火墙
sudo ufw status

# 5. 重启 ROS daemon
ros2 daemon stop
ros2 daemon start
```

**解决方案：**

```bash
# 确保两台机器配置完全一致
export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

# 临时关闭防火墙测试
sudo ufw disable

# 如果是虚拟机，检查网络适配器设置为"桥接模式"
```

### 6.5 话题列表为空

**问题：`ros2 topic list` 返回空**

**解决方案：**

```bash
# 1. 确认已 source ROS 2 环境
source /opt/ros/jazzy/setup.bash

# 2. 启动一个节点后再查看
ros2 run demo_nodes_cpp talker &
ros2 topic list

# 3. 检查 ROS daemon
ros2 daemon stop && ros2 daemon start
```

### 6.6 时钟同步警告

**问题：多机通信时出现时间戳警告**

**解决方案：**

```bash
# 安装并启用 NTP 同步
sudo apt install -y chrony
sudo systemctl enable chrony
sudo systemctl start chrony

# 检查同步状态
chronyc tracking
```

---

## 7. 本仓库 ROS 2 集成

### 7.1 话题定义

本仓库的 `gamepad_to_ros2` 示例使用以下话题（以 `arm_namespace=right_arm` 为例）：

| 方向 | 话题名 | 消息类型 | 说明 |
|------|--------|----------|------|
| 订阅 | `/right_arm/teleoperation/cur_joint_states` | `sensor_msgs/JointState` | 当前关节状态 |
| 订阅 | `/right_arm/teleoperation/cur_pose` | `geometry_msgs/PoseStamped` | 当前末端位姿 |
| 发布 | `/right_arm/teleoperate_joint_states` | `sensor_msgs/JointState` | 目标关节命令 |
| 发布 | `/right_arm/teleoperate_pose` | `geometry_msgs/PoseStamped` | 目标位姿命令 |

### 7.2 运行 teleoperate 脚本

```bash
# Pose 模式控制
python examples/gamepad_to_ros2/teleoperate.py --arm right_arm --control_mode pose

# Joint 模式控制
python examples/gamepad_to_ros2/teleoperate.py --arm right_arm --control_mode joint
```

### 7.3 调试命令

```bash
# 查看所有话题
ros2 topic list

# 查看话题详情
ros2 topic info /right_arm/teleoperation/cur_pose

# 实时查看话题数据
ros2 topic echo /right_arm/teleoperation/cur_pose

# 查看 ROS 节点图
ros2 node list
ros2 topic list
```

---

## 附录：完整安装脚本

```bash
#!/bin/bash
# ROS 2 Jazzy 完整安装脚本
# 适用于 Ubuntu 24.04 LTS

set -e

echo "=== ROS 2 Jazzy 安装脚本 ==="

# 1. 更新系统
echo "[1/7] 更新系统..."
sudo apt update && sudo apt upgrade -y

# 2. 安装基础工具
echo "[2/7] 安装基础工具..."
sudo apt install -y curl gnupg lsb-release locales
sudo locale-gen en_US en_US.UTF-8

# 3. 添加 ROS 2 源
echo "[3/7] 添加 ROS 2 软件源..."
sudo mkdir -p /etc/apt/keyrings
curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key | \
  sudo tee /etc/apt/keyrings/ros-archive-keyring.gpg >/dev/null

echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/ros-archive-keyring.gpg] \
  http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | \
  sudo tee /etc/apt/sources.list.d/ros2.list

sudo apt update

# 4. 安装 ROS 2
echo "[4/7] 安装 ROS 2 Jazzy..."
sudo apt install -y ros-jazzy-desktop ros-dev-tools ros-jazzy-rmw-cyclonedds-cpp

# 5. 配置环境变量
echo "[5/7] 配置环境变量..."
cat >> ~/.bashrc << 'EOF'

# ROS 2 Jazzy
source /opt/ros/jazzy/setup.bash
export LANG=en_US.UTF-8
export ROS_DOMAIN_ID=0
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
EOF

# 6. 加载环境
echo "[6/7] 加载环境变量..."
source ~/.bashrc

# 7. 验证安装
echo "[7/7] 验证安装..."
ros2 topic list

echo "=== 安装完成！==="
echo "请重新打开终端或运行 'source ~/.bashrc' 使环境变量生效"
```

保存为 `install_ros2.sh`，然后执行：

```bash
chmod +x install_ros2.sh
./install_ros2.sh
```

---

**文档版本：** 1.0
**更新日期：** 2025-01-12
**适用版本：** Ubuntu 24.04 + ROS 2 Jazzy
