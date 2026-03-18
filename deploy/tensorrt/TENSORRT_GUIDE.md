# TensorRT 指南

## 1. TensorRT 是什么

TensorRT 是 NVIDIA 提供的高性能深度学习推理优化库，主要用于把训练好的模型部署到 NVIDIA GPU 上，以更低延迟、更高吞吐运行。

它的核心目标不是训练，而是 **推理加速**。

典型流程：

```text
PyTorch / TensorFlow / ONNX 模型
        ↓
   TensorRT 解析与优化
        ↓
   生成 Engine(推理引擎)
        ↓
   在 GPU 上高效执行
```

适用场景：
- 机器人实时控制
- 自动驾驶感知
- 边缘设备视觉推理
- 大模型推理中的部分子图加速
- Jetson Orin / Xavier 等端侧部署

---

## 2. TensorRT 的核心原理

TensorRT 的本质是：
**把通用深度学习计算图，编译成适合当前 NVIDIA 硬件执行的最优推理计划。**

它主要做以下几件事：

### 2.1 层融合（Layer Fusion）
把多个连续算子融合成更少的 kernel，减少显存读写和 kernel launch 开销。

例如：
- Conv + Bias + ReLU
- Conv + BatchNorm + Activation

好处：
- 更少访存
- 更少 kernel 调度
- 延迟更低

### 2.2 精度降低
TensorRT 支持：
- FP32
- FP16
- INT8
- 部分平台支持更低精度

精度越低，通常：
- 速度越快
- 显存占用越少
- 但精度损失风险更高

Jetson Orin 上常见选择：
- **FP16：最常用，收益明显，风险较低**
- **INT8：更快，但需要校准**

### 2.3 Kernel 自动选择
同一个算子可能有多种实现方式，TensorRT 会基于：
- 当前 GPU 架构
- 输入 shape
- workspace 大小
- 精度模式

自动选择最快实现。

### 2.4 内存优化
TensorRT 会尽量复用中间 buffer，减少不必要的显存分配。

好处：
- 降低显存占用
- 减少 malloc/free 开销
- 提高稳定性

### 2.5 Engine 序列化
优化完成后，TensorRT 会生成 `.trt` / engine 文件。

这个 engine：
- 和硬件强相关
- 和 TensorRT 版本强相关
- 和输入 shape / profile 相关

因此通常不能随便跨平台复用。

---

## 3. TensorRT 的几个关键概念

### 3.1 ONNX
TensorRT 最常见的输入格式是 ONNX。

常见流程：
```text
PyTorch -> ONNX -> TensorRT Engine
```

### 3.2 Engine
Engine 是最终的推理执行文件，里面已经包含：
- 图优化结果
- kernel 选择结果
- 内存规划结果

### 3.3 Execution Context
同一个 Engine 可以创建多个 Context。

一般理解：
- Engine = 编译后的程序
- Context = 一次运行时实例

### 3.4 Workspace
Workspace 是 TensorRT 在构建或执行时可使用的临时显存空间。

通常：
- workspace 越大，可选择的优化策略越多
- 太小可能导致构建失败或性能变差

### 3.5 Dynamic Shape
如果模型输入 shape 不固定，需要配置 optimization profile。

例如：
- batch size 动态
- 图像分辨率动态
- 序列长度动态

---

## 4. TensorRT 如何使用

## 4.1 标准部署流程

### 第一步：导出 ONNX
以 PyTorch 为例：

```python
torch.onnx.export(
    model,
    dummy_input,
    "model.onnx",
    opset_version=17,
    input_names=["input"],
    output_names=["output"],
)
```

### 第二步：生成 TensorRT engine
命令行方式：

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx=/home/galbot/VLA_PROJECTS/lerobotpiper/deploy/trt_engines/pi05_model.onnx \
  --saveEngine=model.trt \
  --fp16 \
  --workspace=4096
```

### 第三步：加载 engine 推理
Python 中通常用：
- `tensorrt`
- `pycuda` 或 CUDA runtime

基本步骤：
1. 反序列化 engine
2. 创建 execution context
3. 分配输入/输出 buffer
4. H2D 拷贝
5. 执行推理
6. D2H 拷贝

---

## 4.2 在 Jetson Orin 上的常见实践

在 Orin 上常见组合：
- JetPack 自带 TensorRT
- PyTorch 模型先导出 ONNX
- 用 `trtexec` 或 Python API 构建 engine
- FP16 作为默认首选

建议：
- 优先使用固定输入 shape
- 优先使用 FP16
- 推理脚本中尽量复用 buffer
- 避免每次推理都重复创建 context

---

## 5. TensorRT 常见优化策略

### 5.1 先用 FP16
优点：
- 几乎总能获得明显加速
- 比 INT8 更稳
- 改造成本低

### 5.2 再考虑 INT8
适合对延迟极敏感的场景。

代价：
- 需要 calibration dataset
- 精度可能下降
- 调试成本更高

### 5.3 固定 shape 优先
动态 shape 灵活，但通常：
- 构建更复杂
- 优化空间变小
- 性能可能不如静态 shape

### 5.4 尽量减少前后处理开销
很多项目里，真正瓶颈不一定是模型本身，而是：
- 图像 resize
- 数据格式转换
- CPU/GPU 数据拷贝
- 序列化 / 反序列化

所以端到端优化比只看模型延迟更重要。

---

## 6. TensorRT 常见问题

### 6.1 为什么 ONNX 能导出，但 TensorRT 构建失败？
常见原因：
- ONNX opset 不兼容
- 某些算子 TensorRT 不支持
- 动态 shape 配置不正确
- 精度模式不支持
- workspace 太小

排查方法：
- 用 `trtexec --verbose`
- 用 Netron 查看 ONNX 图
- 先尝试 FP32，再尝试 FP16
- 先固定 shape，再做动态 shape

### 6.2 为什么 TensorRT 推理比 PyTorch 快很多？
原因主要有：
- 图优化更激进
- 层融合
- 更优 kernel 选择
- 更少框架开销
- 更好的显存规划

### 6.3 为什么 engine 不能跨机器直接用？
因为 engine 通常和以下因素绑定：
- GPU 架构
- TensorRT 版本
- CUDA 版本
- 驱动环境

所以更稳妥的做法是：
- 分发 ONNX
- 在目标机器上重新 build engine

### 6.4 为什么 TensorRT 精度会下降？
原因通常有：
- FP16 截断
- INT8 量化误差
- 不同算子实现差异

处理方法：
- 先从 FP32 对齐输出
- 再尝试 FP16
- 最后再做 INT8
- 做逐层对比

### 6.5 TensorRT 适合训练吗？
不适合。TensorRT 主要面向推理，不面向训练。

### 6.6 TensorRT 和 TorchScript / ONNX Runtime 的区别？
简化理解：
- **TorchScript**：PyTorch 内部部署方案
- **ONNX Runtime**：通用推理框架，跨平台强
- **TensorRT**：NVIDIA GPU 上性能极强，但平台绑定更强

如果目标是 NVIDIA GPU 极致性能，通常选 TensorRT。

---

## 7. 面试常问问题与回答

### Q1：TensorRT 的核心作用是什么？
**答：**
TensorRT 是 NVIDIA 的推理优化与执行框架，主要作用是把深度学习模型编译成适合 NVIDIA GPU 执行的高性能 engine，通过层融合、低精度计算、kernel 自动选择和内存优化来降低推理延迟、提高吞吐。

### Q2：TensorRT 为什么快？
**答：**
主要因为它做了多方面优化：
1. 层融合，减少 kernel launch 和访存
2. 自动选择最优 kernel
3. 支持 FP16 / INT8
4. 更高效的显存管理
5. 针对具体 GPU 架构做编译优化

### Q3：TensorRT 的部署流程是什么？
**答：**
通常是：
1. 训练得到 PyTorch 模型
2. 导出 ONNX
3. 用 TensorRT 构建 engine
4. 在推理程序里加载 engine 并执行推理

### Q4：什么是 engine？
**答：**
Engine 是 TensorRT 优化编译后的推理执行文件，里面已经包含计算图优化、kernel 选择和内存规划，是最终部署时真正运行的对象。

### Q5：什么是 context？
**答：**
Context 是 engine 的运行时执行实例。一个 engine 可以对应多个 context，用于不同线程或不同执行流。

### Q6：FP16 和 INT8 的区别？
**答：**
- FP16：部署最常用，速度提升明显，精度损失较小
- INT8：更快、更省显存，但需要校准，精度风险更高

实际项目里通常先落地 FP16，再评估是否需要 INT8。

### Q7：动态 shape 和静态 shape 的区别？
**答：**
- 静态 shape：性能通常更好，构建更简单
- 动态 shape：更灵活，但需要 profile，性能可能略差

如果业务输入固定，优先静态 shape。

### Q8：TensorRT 部署失败时怎么排查？
**答：**
我通常按以下顺序排查：
1. 检查 ONNX 是否可视化正常
2. 检查 opset 是否兼容
3. 用 `trtexec --verbose` 看报错
4. 看是否有不支持的算子
5. 先去掉动态 shape
6. 先用 FP32，再切 FP16
7. 增大 workspace

### Q9：为什么 TensorRT engine 不建议直接跨设备复用？
**答：**
因为 engine 和具体硬件、TensorRT 版本、CUDA 版本绑定很强。通常更推荐分发 ONNX，在目标设备本地重新 build engine。

### Q10：项目里怎么衡量 TensorRT 是否真的有收益？
**答：**
不能只看单次模型 forward，要看端到端指标：
- 平均延迟 / P95 / P99
- 吞吐
- 显存占用
- CPU 占用
- 前处理 + 推理 + 后处理总时延
- 长时间运行稳定性

---

## 8. 实际项目回答模板

如果面试官问：**你做过 TensorRT 部署吗？**

你可以这样答：

> 做过。在 Jetson Orin 上，我把 PyTorch 模型先导出为 ONNX，再使用 TensorRT 构建 FP16 engine。过程中重点处理了 Python 环境兼容、ONNX 导出、TensorRT engine 构建和推理脚本集成。实际收益主要体现在推理延迟下降和吞吐提升。同时我也关注了 TensorRT 与具体硬件、TensorRT 版本绑定的问题，所以更倾向于在目标设备本地构建 engine，而不是直接跨设备复用。

如果面试官问：**TensorRT 最大的难点是什么？**

可以答：

> 最大难点通常不是“跑起来”，而是“稳定可复现地跑起来”。比如 ONNX 算子兼容性、动态 shape、精度损失、前后处理瓶颈、不同 JetPack/TensorRT 版本差异，这些都可能导致部署结果和训练环境不一致。

---

## 9. 结论

TensorRT 适合：
- NVIDIA GPU 上的高性能推理
- 端侧实时部署
- 延迟敏感场景

TensorRT 不适合：
- 训练
- 强跨平台通用部署
- 对兼容性要求极低但不追求极致性能的场景

一句话总结：

> **TensorRT 是 NVIDIA 平台上把模型“部署快、跑得稳、延迟低”的核心工具。**
