# Piper 机械臂快速开始指南

## 前置条件检查

### 1. 硬件准备
- [x] Agilex Piper 机械臂
- [x] CAN 转接器（已连接到电脑）
- [x] 游戏手柄（Xbox、PS4/PS5 或兼容型号）
- [x] （可选）USB 摄像头

### 2. 系统准备
```bash
# 检查 CAN 设备
ls /dev/can*  # 应该看到 can0 或类似设备

# 检查手柄
ls /dev/input/js*  # 应该看到 js0 或类似设备
```

## 安装步骤

### Step 1: 安装基本依赖
```bash
cd /home/ljw/lerobot_piper

# 安装 Python 包
pip install pygame piper_sdk scipy numpy
```

### Step 2: 安装运动学依赖（可选，用于位姿模式）
```bash
# 创建新的 conda 环境（推荐）
conda create -n lerobot_piper python=3.10
conda activate lerobot_piper

# 安装运动学依赖
pip install yourdfpy "numpy<=1.26.0"
pip install jax jaxlib jaxls jaxlie
pip install pyroki@git+https://github.com/chungmin99/pyroki.git@f234516
```

### Step 3: 配置 CAN 总线
```bash
# 设置 CAN 总线（每次重启后需要运行）
sudo ip link set can0 type can bitrate 1000000
sudo ip link set can0 up

# 验证 CAN 总线状态
ip link show can0
# 应该看到 "UP" 状态
```

## 5分钟快速测试

### 测试 1: 连接机器人（30秒）
```bash
cd /home/ljw/lerobot_piper

python3 -c "
from src.lerobot.robots.piper_follower import PiperFollower, PiperRobotConfig

config = PiperRobotConfig(port='can0')
robot = PiperFollower(config)

print('连接中...')
robot.connect()
print('✅ 连接成功！')

print('读取状态...')
obs = robot.get_observation()
print(f'✅ 关节位置: {[obs[f\"joint_{i}.pos\"] for i in range(1, 7)]}')

robot.disconnect()
print('✅ 断开连接成功！')
"
```

### 测试 2: 手柄连接（30秒）
```bash
python3 -c "
from src.lerobot.teleoperators.piper_gamepad import PiperGamepadTeleop, PiperGamepadTeleopConfig

config = PiperGamepadTeleopConfig()
teleop = PiperGamepadTeleop(config)

print('连接手柄...')
teleop.connect()
print('✅ 手柄连接成功！')

print('移动摇杆，按 Ctrl+C 退出...')
import time
for i in range(10):
    action = teleop.get_action()
    print(f'动作: {action}')
    time.sleep(0.5)

teleop.disconnect()
print('✅ 手柄断开成功！')
"
```

### 测试 3: 遥操控制（1分钟）
```bash
# 运行 1 分钟的遥操测试
python src/lerobot/examples/piper_teleoperation_example.py \
    --mode teleop \
    --duration 60 \
    --port can0
```

## 第一次录制数据

### 准备工作
1. 确保机械臂周围安全
2. 手柄已连接
3. （可选）摄像头已连接

### 录制单个 episode
```bash
python src/lerobot/examples/piper_teleoperation_example.py \
    --mode record \
    --port can0 \
    --dataset-path data/my_first_demo \
    --num-episodes 1
```

### 操作流程
1. 程序启动后，按 **RB 键** 开始录制
2. 使用手柄控制机械臂完成任务
3. 任务完成后，按 **Y 键** 标记成功
4. 数据自动保存到 `data/my_first_demo/`

### 手柄按键说明
```
录制控制：
  RB    - 开始录制（干预标志）
  Y     - 标记成功
  A     - 标记失败
  X     - 重新录制

机械臂控制（关节模式）：
  左摇杆  - 控制关节 1 和 2
  右摇杆  - 控制关节 3 和 6
  方向键  - 控制关节 4 和 5
  LT    - 关闭夹爪
  RT    - 打开夹爪
  Start - 切换关节/位姿模式
```

## 常见问题解决

### 问题 1: 找不到 CAN 设备
```bash
# 检查 CAN 模块
lsmod | grep can

# 加载 CAN 模块（如果需要）
sudo modprobe can
sudo modprobe can_raw
sudo modprobe vcan

# 重新配置 CAN
sudo ip link set can0 type can bitrate 1000000
sudo ip link set can0 up
```

### 问题 2: 手柄未检测到
```bash
# 检查手柄连接
ls /dev/input/js*

# 测试手柄输入
jstest /dev/input/js0

# 如果没有 jstest，安装它
sudo apt-get install joystick
```

### 问题 3: 权限不足
```bash
# 临时解决（需要 sudo 密码）
sudo python src/lerobot/examples/piper_teleoperation_example.py ...

# 永久解决（添加用户到 dialout 组）
sudo usermod -a -G dialout $USER
# 注销后重新登录生效
```

### 问题 4: ImportError
```bash
# 确保在正确的目录
cd /home/ljw/lerobot_piper

# 设置 PYTHONPATH
export PYTHONPATH=/home/ljw/lerobot_piper/src:$PYTHONPATH

# 或者使用完整路径
python -m lerobot.examples.piper_teleoperation_example ...
```

### 问题 5: 运动学求解失败
```bash
# 检查 URDF 路径
ls src/lerobot/robots/piper_follower/piper/piper.urdf

# 使用绝对路径
python src/lerobot/examples/piper_teleoperation_example.py \
    --mode teleop \
    --urdf-path /home/ljw/lerobot_piper/src/lerobot/robots/piper_follower/piper/piper.urdf
```

## 进阶使用

### 1. 使用位姿模式控制
```bash
python src/lerobot/examples/piper_teleoperation_example.py \
    --mode teleop \
    --control-mode pose \
    --urdf-path src/lerobot/robots/piper_follower/piper/piper.urdf
```

### 2. 录制带相机的数据
```python
from lerobot.robots.piper_follower import PiperRobotConfig
from lerobot.cameras import OpenCVCameraConfig

config = PiperRobotConfig(
    port="can0",
    cameras={
        "top": OpenCVCameraConfig(
            index_or_path=0,
            width=640,
            height=480,
            fps=30
        )
    }
)
# ... 其余代码
```

### 3. 批量录制
```bash
# 录制 50 个 episode
python src/lerobot/examples/piper_teleoperation_example.py \
    --mode record \
    --port can0 \
    --dataset-path data/large_dataset \
    --num-episodes 50
```

### 4. 查看录制的数据
```bash
# 使用 LeRobot 的可视化工具
python -m lerobot.scripts.visualize_dataset \
    --repo-id data/my_first_demo \
    --episode-index 0
```

## 性能优化建议

### 1. 提高控制频率
```python
# 在遥操循环中
time.sleep(1/100)  # 100Hz 而不是默认的 100Hz
```

### 2. 降低相机分辨率
```python
cameras={
    "top": OpenCVCameraConfig(
        index_or_path=0,
        width=320,  # 降低分辨率
        height=240,
        fps=30
    )
}
```

### 3. 使用更快的 IK 求解
```python
kinematics = PiperKinematics(
    urdf_path="...",
    ik_max_iters=50  # 减少迭代次数（默认 100）
)
```

## 下一步

1. **阅读详细文档**
   - `src/lerobot/robots/piper_follower/README_CN.md`
   - `PIPER_INTEGRATION_SUMMARY.md`

2. **训练策略**
   - 使用录制的数据训练 ACT、Diffusion 等策略
   - 参考 LeRobot 主仓库的训练教程

3. **贡献代码**
   - 报告 bug 或提交改进建议
   - 添加新功能或优化现有代码

## 技术支持

### 文档
- 📖 详细文档: `src/lerobot/robots/piper_follower/README_CN.md`
- 📋 集成总结: `PIPER_INTEGRATION_SUMMARY.md`
- 📂 文件清单: `INTEGRATION_FILES.md`

### 代码示例
- 💻 示例代码: `src/lerobot/examples/piper_teleoperation_example.py`

### 在线资源
- LeRobot 主仓库: https://github.com/huggingface/lerobot
- Piper SDK 文档: [Agilex 官方文档]
- PyRoKi 文档: https://github.com/chungmin99/pyroki

## 检查清单

安装完成后，请确认：

- [ ] CAN 总线已配置并处于 UP 状态
- [ ] 机器人可以成功连接和断开
- [ ] 手柄可以成功连接并读取输入
- [ ] 可以进行基本的遥操控制
- [ ] （可选）运动学求解器工作正常
- [ ] 可以成功录制数据

全部完成？恭喜你，可以开始使用 Piper 进行机器人学习了！🎉

---

**最后更新**: 2025-01
**版本**: 1.0
**状态**: ✅ 稳定

