# 从源码编译安装 librealsense 和 pyrealsense2

本文档介绍如何从源码编译安装 Intel RealSense SDK (librealsense) 及其 Python 绑定 (pyrealsense2)。

从源码编译的优势：

- 获得完整的 Python 绑定（包含 `__version__` 等属性）
- 支持最新硬件和功能
- 可针对特定平台优化（如 ARM/aarch64）
- 可自定义编译选项

## 系统要求

- Ubuntu 20.04 / 22.04 / 24.04 (或其他 Linux 发行版)
- Python 3.8+
- CMake 3.12+
- GCC 7.0+ 或 Clang 6.0+

## 1. 安装依赖

### Ubuntu/Debian

```bash
# 更新包列表
sudo apt update

# 安装编译工具
sudo apt install -y \
    build-essential \
    cmake \
    git \
    pkg-config

# 安装 librealsense 依赖
sudo apt install -y \
    libssl-dev \
    libusb-1.0-0-dev \
    libudev-dev \
    libgtk-3-dev \
    libglfw3-dev \
    libgl1-mesa-dev \
    libglu1-mesa-dev

# 安装 Python 开发包
sudo apt install -y \
    python3-dev \
    python3-pip \
    pybind11-dev
```

### 可选：安装 OpenCV（用于示例程序）

```bash
sudo apt install -y libopencv-dev
```

## 2. 下载源码

```bash
# 克隆仓库
git clone https://github.com/IntelRealSense/librealsense.git
cd librealsense

# 查看可用版本
git tag | grep -E "^v2\." | tail -10

# 切换到稳定版本（推荐）
git checkout v2.56.2  # 或其他稳定版本
```

## 3. 设置 udev 规则（Linux 必需）

```bash
# 复制 udev 规则文件
sudo cp config/99-realsense-libusb.rules /etc/udev/rules.d/

# 重新加载 udev 规则
sudo udevadm control --reload-rules && sudo udevadm trigger

# 将当前用户添加到 plugdev 组
sudo usermod -aG plugdev $USER

# 注意：需要重新登录或重启才能生效
```

## 4. 编译安装

### 4.1 创建构建目录

```bash
mkdir build && cd build
```

### 4.2 配置 CMake

**基本配置（推荐）：**

```bash
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_PYTHON_BINDINGS=ON \
    -DPYTHON_EXECUTABLE=$(which python3) \
    -DBUILD_EXAMPLES=OFF \
    -DBUILD_GRAPHICAL_EXAMPLES=OFF
```

**完整配置（包含示例和工具）：**

```bash
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_PYTHON_BINDINGS=ON \
    -DPYTHON_EXECUTABLE=$(which python3) \
    -DBUILD_EXAMPLES=ON \
    -DBUILD_GRAPHICAL_EXAMPLES=ON \
    -DBUILD_WITH_OPENMP=ON \
    -DBUILD_UNIT_TESTS=OFF
```

**针对 Conda 环境：**

```bash
# 激活你的 conda 环境
conda activate your_env_name

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_PYTHON_BINDINGS=ON \
    -DPYTHON_EXECUTABLE=$(which python) \
    -DPYTHON_INCLUDE_DIR=$(python -c "from sysconfig import get_paths; print(get_paths()['include'])") \
    -DPYTHON_LIBRARY=$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))")/libpython$(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')").so \
    -DBUILD_EXAMPLES=OFF \
    -DBUILD_GRAPHICAL_EXAMPLES=OFF
```

**针对 ARM/aarch64 平台：**

```bash
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_PYTHON_BINDINGS=ON \
    -DPYTHON_EXECUTABLE=$(which python3) \
    -DBUILD_EXAMPLES=OFF \
    -DBUILD_GRAPHICAL_EXAMPLES=OFF \
    -DFORCE_RSUSB_BACKEND=ON  # 某些 ARM 平台需要
```

### 4.3 编译

```bash
# 使用所有 CPU 核心编译（可能需要 10-30 分钟）
make -j$(nproc)

# 或指定核心数（如内存不足）
make -j4
```

### 4.4 安装

**方法 A：系统级安装**

```bash
sudo make install

# 更新动态链接库缓存
sudo ldconfig
```

**方法 B：仅安装 Python 绑定到当前环境**

```bash
# 找到编译好的 .so 文件
ls wrappers/python/*.so

# 复制到 Python site-packages
cp wrappers/python/pyrealsense2*.so $(python -c "import site; print(site.getsitepackages()[0])")/

# 或者使用 pip 安装（如果有 setup.py）
cd ../wrappers/python
pip install .
```

## 5. 验证安装

```bash
# 测试 Python 绑定
python3 -c "
import pyrealsense2 as rs
print('pyrealsense2 版本:', rs.__version__)
print('模块路径:', rs.__file__)

# 列出连接的设备
ctx = rs.context()
devices = ctx.query_devices()
print(f'检测到 {len(devices)} 个 RealSense 设备')
for dev in devices:
    print(f'  - {dev.get_info(rs.camera_info.name)} ({dev.get_info(rs.camera_info.serial_number)})')
"
```

**预期输出：**

```
pyrealsense2 版本: 2.56.2
模块路径: /usr/local/lib/python3.10/site-packages/pyrealsense2.cpython-310-x86_64-linux-gnu.so
检测到 1 个 RealSense 设备
  - Intel RealSense D405 (323622273001)
```

## 6. 常见问题

### 6.1 找不到 Python 绑定

```bash
# 检查 .so 文件位置
find /usr -name "pyrealsense2*.so" 2>/dev/null
find ~/.local -name "pyrealsense2*.so" 2>/dev/null

# 添加到 PYTHONPATH
export PYTHONPATH=/usr/local/lib/python3.10/site-packages:$PYTHONPATH
```

### 6.2 权限问题（无法访问设备）

```bash
# 确保 udev 规则已安装
ls /etc/udev/rules.d/ | grep realsense

# 检查用户组
groups $USER | grep plugdev

# 如果没有，添加用户到 plugdev 组
sudo usermod -aG plugdev $USER
# 然后重新登录
```

### 6.3 CMake 找不到 Python

```bash
# 明确指定 Python 路径
cmake .. \
    -DPYTHON_EXECUTABLE=/path/to/python \
    -DPYTHON_INCLUDE_DIR=/path/to/python/include/python3.x \
    -DPYTHON_LIBRARY=/path/to/libpython3.x.so \
    ...
```

### 6.4 编译内存不足

```bash
# 减少并行编译数
make -j2

# 或创建 swap 文件
sudo fallocate -l 4G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

### 6.5 与 pip 安装的版本冲突

```bash
# 先卸载 pip 版本
pip uninstall pyrealsense2

# 然后安装源码编译版本
```

## 7. 卸载

### 卸载系统级安装

```bash
cd librealsense/build
sudo make uninstall

# 或手动删除
sudo rm -rf /usr/local/lib/librealsense*
sudo rm -rf /usr/local/include/librealsense2
sudo rm -f /usr/local/lib/python*/site-packages/pyrealsense2*
```

### 卸载 Python 绑定

```bash
pip uninstall pyrealsense2
# 或
rm $(python -c "import site; print(site.getsitepackages()[0])")/pyrealsense2*.so
```

## 8. 参考链接

- [librealsense GitHub](https://github.com/IntelRealSense/librealsense)
- [官方安装文档](https://github.com/IntelRealSense/librealsense/blob/master/doc/installation.md)
- [Python 绑定文档](https://github.com/IntelRealSense/librealsense/tree/master/wrappers/python)
- [支持的设备列表](https://www.intelrealsense.com/developers/)

# 最终解决方案

有，而且最简单的那种就是：**别让 pip 去装它**，而是把你“源码编译出来能跑的那份 `.so`”用 **软链接/复制** 的方式放进你的 venv/site-packages——效果就会和你现在源码安装的一样（本质上就是同一个二进制扩展在用）。

你现在已知“好用的那份”在：

`/home/niic/miniconda3/envs/lxj_any/lib/python3.10/site-packages/pyrealsense2.cpython-310-aarch64-linux-gnu.so`

---

## ✅ 最简单方案（推荐）：在 venv 里复用这份 `.so`

**目标：让 venv 的 `import pyrealsense2` 直接加载这份 `.so`**

### 1) 进入 venv

```bash
cd ~/lijiawei/lerobotpiper
source venv/bin/activate
```

### 2) 把 pip 装的“壳子包”卸掉（非常关键）

你 venv 现在导入的是 `pyrealsense2/__init__.py` 这种目录包，会遮蔽 `.so`。

```bash
pip uninstall -y pyrealsense2
rm -rf venv/lib/python3.10/site-packages/pyrealsense2 2>/dev/null || true
```

### 3) 把能跑的 `.so` 链接进 venv 的 site-packages

```bash
ln -sf /home/niic/miniconda3/envs/lxj_any/lib/python3.10/site-packages/pyrealsense2.cpython-310-aarch64-linux-gnu.so \
      venv/lib/python3.10/site-packages/pyrealsense2.cpython-310-aarch64-linux-gnu.so
```

或者

```bash
cp /home/niic/miniconda3/envs/lxj_any/lib/python3.10/site-packages/pyrealsense2.cpython-310-aarch64-linux-gnu.so \
      venv/lib/python3.10/site-packages/pyrealsense2.cpython-310-aarch64-linux-gnu.so
```

### 4) 验证（必须看到 `.so` 路径）

```bash
python -c "import pyrealsense2 as rs; print(rs.__file__); print(getattr(rs,'__version__','no_version'))"
```

如果输出里是 `.so` 路径，并且能打印版本号（比如 2.55.1），就成功了。

---

## ✅ 顺手再做一个“防炸”操作：删掉坏的配置文件

你之前报过 `.realsense-config.json` 为空会导致 `rs.context()` 炸：

```bash
mv ~/.realsense-config.json ~/.realsense-config.json.bak 2>/dev/null || true
```

---

## 你问的“pip 安装也能和源码安装一样”——更严格的两种理解

### ✅（1）“运行效果一样”

上面这个软链接方案就是最简单、最稳的答案：
**运行起来就是同一份二进制**，效果=源码安装。

### ✅（2）“pip list 里也能看到 pyrealsense2”

这就不可能“完全一样简单”，因为你源码那种是“裸 `.so`”，没有 `dist-info` 元数据；pip 要显示它，需要**用可打包的方式安装**（`pip install .` 或 wheel），或者你手工造元数据（不推荐）。

如果你只是想“别再出现 venv 装到假 pyrealsense2 的情况”，那就用上面的软链接方案即可。
