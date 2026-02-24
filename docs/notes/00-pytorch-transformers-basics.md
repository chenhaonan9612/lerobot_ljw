# PyTorch 和 Transformers 基础知识

## 目录
1. [PyTorch 核心概念](#pytorch-核心概念)
2. [Transformers 库架构](#transformers-库架构)
3. [机器人学习中的常见模式](#机器人学习中的常见模式)
4. [准备工作](#准备工作)

---

## PyTorch 核心概念

### 1.1 张量 (Tensor)

张量是 PyTorch 中的核心数据结构，类似于 NumPy 的数组，但可以在 GPU 上运行并支持自动微分。

```python
import torch

# 创建张量的几种方式
x = torch.tensor([1, 2, 3])                    # 从列表创建
y = torch.zeros(3, 4)                          # 创建全零张量
z = torch.randn(2, 3)                          # 创建随机张量

# 张量的形状和维度
print(z.shape)      # torch.Size([2, 3])
print(z.ndim)       # 2
print(z.dtype)      # torch.float32

# 张量操作
a = torch.tensor([[1, 2], [3, 4]])
b = torch.tensor([[5, 6], [7, 8]])

c = a + b           # 逐元素加法
d = torch.matmul(a, b)  # 矩阵乘法
e = a.transpose(0, 1)   # 转置
```

**在机器人学习中的应用：**
- 图像数据：`(batch_size, channels, height, width)`
- 动作序列：`(batch_size, sequence_length, action_dim)`
- 状态向量：`(batch_size, state_dim)`

### 1.2 自动微分 (Autograd)

PyTorch 的自动微分系统可以自动计算梯度，这是训练神经网络的核心。

```python
# 创建需要梯度的张量
x = torch.tensor([2.0], requires_grad=True)
y = torch.tensor([3.0], requires_grad=True)

# 定义计算
z = x ** 2 + y ** 3

# 反向传播计算梯度
z.backward()

print(x.grad)  # dz/dx = 2x = 4.0
print(y.grad)  # dz/dy = 3y^2 = 27.0
```

**关键概念：**
- `requires_grad=True`：标记需要计算梯度的张量
- `.backward()`：执行反向传播
- `.grad`：访问计算出的梯度
- `torch.no_grad()`：在推理时禁用梯度计算以节省内存

```python
# 推理时不需要梯度
with torch.no_grad():
    prediction = model(input_data)
```

### 1.3 神经网络模块 (nn.Module)

`nn.Module` 是所有神经网络的基类。

```python
import torch.nn as nn
import torch.nn.functional as F

class SimpleNet(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        # 定义层
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # 定义前向传播
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 使用模型
model = SimpleNet(input_dim=10, hidden_dim=64, output_dim=5)
input_data = torch.randn(32, 10)  # batch_size=32
output = model(input_data)         # shape: (32, 5)
```

**重要方法：**
- `__init__`：初始化层和参数
- `forward`：定义前向传播逻辑
- `.parameters()`：获取所有可训练参数
- `.eval()` / `.train()`：切换评估/训练模式

### 1.4 常用层和操作

```python
# 线性层（全连接层）
linear = nn.Linear(in_features=128, out_features=64)

# 卷积层（用于图像）
conv = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, padding=1)

# 归一化层
layer_norm = nn.LayerNorm(normalized_shape=128)
batch_norm = nn.BatchNorm1d(num_features=64)

# 激活函数
relu = nn.ReLU()
gelu = nn.GELU()  # Transformers 中常用

# Dropout（防止过拟合）
dropout = nn.Dropout(p=0.1)

# 嵌入层（用于离散输入）
embedding = nn.Embedding(num_embeddings=1000, embedding_dim=128)
```

### 1.5 损失函数和优化器

```python
# 常见损失函数
mse_loss = nn.MSELoss()           # 均方误差（回归）
ce_loss = nn.CrossEntropyLoss()   # 交叉熵（分类）
l1_loss = nn.L1Loss()             # L1 损失

# 优化器
from torch.optim import Adam, AdamW

optimizer = AdamW(
    model.parameters(),
    lr=1e-4,              # 学习率
    weight_decay=0.01     # 权重衰减（正则化）
)

# 训练循环示例
for epoch in range(num_epochs):
    for batch in dataloader:
        # 前向传播
        predictions = model(batch['input'])
        loss = mse_loss(predictions, batch['target'])

        # 反向传播
        optimizer.zero_grad()  # 清空梯度
        loss.backward()        # 计算梯度
        optimizer.step()       # 更新参数
```

---

## Transformers 库架构

Hugging Face Transformers 库提供了统一的接口来使用各种预训练模型。

### 2.1 核心组件

Transformers 库的模型通常由三个核心组件组成：

```
┌─────────────────────────────────────────┐
│           Transformers 模型              │
├─────────────────────────────────────────┤
│  1. Config (配置类)                      │
│     - 定义模型架构参数                    │
│     - 可序列化为 JSON                    │
│                                          │
│  2. Model (模型类)                       │
│     - 继承自 PreTrainedModel            │
│     - 实现具体的神经网络架构              │
│                                          │
│  3. Processor/Tokenizer (处理器)         │
│     - 预处理输入数据                     │
│     - 后处理模型输出                     │
└─────────────────────────────────────────┘
```

### 2.2 PreTrainedConfig

配置类存储模型的所有超参数。

```python
from transformers import PretrainedConfig

class MyModelConfig(PretrainedConfig):
    model_type = "my_model"  # 模型类型标识

    def __init__(
        self,
        hidden_size=768,
        num_layers=12,
        num_heads=12,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads

# 使用配置
config = MyModelConfig(hidden_size=1024, num_layers=24)

# 保存和加载配置
config.save_pretrained("./my_model")
loaded_config = MyModelConfig.from_pretrained("./my_model")
```

**在 LeRobot 中的应用：**
```python
from lerobot.policies.pi0.configuration_pi0 import PI0Config

config = PI0Config(
    vision_backbone="google/siglip-so400m-patch14-384",
    language_model="google/gemma-2b-it",
    action_dim=7,
    chunk_size=50
)
```

### 2.3 PreTrainedModel

模型类实现具体的神经网络架构。

```python
from transformers import PreTrainedModel
import torch.nn as nn

class MyModel(PreTrainedModel):
    config_class = MyModelConfig  # 关联配置类

    def __init__(self, config):
        super().__init__(config)

        # 根据配置初始化层
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=config.hidden_size,
                nhead=config.num_heads
            ),
            num_layers=config.num_layers
        )

        # 初始化权重
        self.post_init()

    def forward(self, input_ids, attention_mask=None):
        # 实现前向传播
        outputs = self.encoder(input_ids)
        return outputs

# 使用模型
config = MyModelConfig()
model = MyModel(config)

# 保存和加载模型
model.save_pretrained("./my_model")
loaded_model = MyModel.from_pretrained("./my_model")
```

**关键方法：**
- `from_pretrained()`：从预训练权重加载模型
- `save_pretrained()`：保存模型权重和配置
- `post_init()`：初始化权重的钩子函数

### 2.4 Processor

处理器负责将原始数据转换为模型可以接受的格式。

```python
from transformers import ProcessorMixin

class MyProcessor(ProcessorMixin):
    def __init__(self, image_processor, tokenizer):
        self.image_processor = image_processor
        self.tokenizer = tokenizer

    def __call__(self, images=None, text=None, **kwargs):
        # 处理图像
        if images is not None:
            image_inputs = self.image_processor(images, **kwargs)

        # 处理文本
        if text is not None:
            text_inputs = self.tokenizer(text, **kwargs)

        # 合并输入
        return {**image_inputs, **text_inputs}

# 使用处理器
from transformers import AutoImageProcessor, AutoTokenizer

image_processor = AutoImageProcessor.from_pretrained("google/siglip-base-patch16-224")
tokenizer = AutoTokenizer.from_pretrained("google/gemma-2b")

processor = MyProcessor(image_processor, tokenizer)

# 处理多模态输入
inputs = processor(
    images=image_list,
    text=["pick up the cup", "move to the left"],
    return_tensors="pt"
)
```

### 2.5 模型输出

Transformers 模型通常返回特殊的输出对象，而不是简单的张量。

```python
from transformers.modeling_outputs import BaseModelOutput

# 模型输出示例
outputs = model(**inputs)

# 访问输出
last_hidden_state = outputs.last_hidden_state  # 主要输出
hidden_states = outputs.hidden_states          # 所有层的隐藏状态（如果配置了）
attentions = outputs.attentions                # 注意力权重（如果配置了）

# 也可以像元组一样访问
first_output = outputs[0]  # 等同于 last_hidden_state
```

---

## 机器人学习中的常见模式

### 3.1 视觉-语言-动作 (VLA) 模型架构

VLA 模型是机器人学习的核心架构，将视觉、语言和动作整合在一起。

```
输入：
┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│   图像观察   │  │  语言指令   │  │  机器人状态  │
└──────┬──────┘  └──────┬──────┘  └──────┬──────┘
       │                │                │
       ▼                ▼                ▼
┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│ 视觉编码器   │  │ 文本编码器   │  │ 状态编码器  │
└──────┬──────┘  └──────┬──────┘  └──────┬──────┘
       │                │                │
       └────────┬───────┴────────┬───────┘
                ▼                ▼
         ┌──────────────────────────┐
         │   多模态融合 Transformer  │
         └────────────┬─────────────┘
                      ▼
         ┌──────────────────────────┐
         │       动作解码器          │
         └────────────┬─────────────┘
                      ▼
输出：   ┌──────────────────────────┐
         │    机器人动作序列         │
         └──────────────────────────┘
```

### 3.2 动作块 (Action Chunking)

机器人控制中常用的技术，一次预测多个未来时间步的动作。

```python
# 传统方法：每次预测一个动作
action_t = model(observation_t)  # shape: (batch, action_dim)

# Action Chunking：一次预测多个动作
action_chunk = model(observation_t)  # shape: (batch, chunk_size, action_dim)
# 例如：chunk_size=50 表示预测未来50步的动作

# 执行时逐步使用
for i in range(chunk_size):
    robot.execute(action_chunk[:, i, :])
```

**优势：**
- 更平滑的动作轨迹
- 减少推理次数，提高效率
- 更好的长期规划能力

### 3.3 Flow Matching（流匹配）

一种生成模型技术，用于生成连续的动作序列。

```python
# Flow Matching 的基本思想
# 1. 从噪声分布开始
noise = torch.randn(batch_size, action_dim)

# 2. 通过学习的向量场逐步去噪
for t in timesteps:
    # 预测从当前状态到目标的"流"
    velocity = model(noise, t, condition)
    # 沿着流移动
    noise = noise + velocity * dt

# 3. 最终得到动作
action = noise
```

**与扩散模型的区别：**
- Flow Matching 直接学习从噪声到数据的路径
- 通常需要更少的采样步骤
- 训练更稳定

### 3.4 位置编码 (Positional Encoding)

Transformer 需要位置信息来理解序列顺序。

```python
def create_sinusoidal_pos_embedding(seq_length, dim):
    """创建正弦位置编码"""
    position = torch.arange(seq_length).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, dim, 2) * -(math.log(10000.0) / dim))

    pos_embedding = torch.zeros(seq_length, dim)
    pos_embedding[:, 0::2] = torch.sin(position * div_term)
    pos_embedding[:, 1::2] = torch.cos(position * div_term)

    return pos_embedding

# 使用位置编码
seq_length, hidden_dim = 100, 768
pos_emb = create_sinusoidal_pos_embedding(seq_length, hidden_dim)

# 添加到输入
input_embeddings = token_embeddings + pos_emb
```

### 3.5 注意力机制 (Attention)

注意力机制让模型关注输入的不同部分。

```python
import torch.nn.functional as F

def scaled_dot_product_attention(query, key, value, mask=None):
    """
    Args:
        query: (batch, num_heads, seq_len_q, head_dim)
        key:   (batch, num_heads, seq_len_k, head_dim)
        value: (batch, num_heads, seq_len_v, head_dim)
    """
    # 计算注意力分数
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    # 应用掩码（可选）
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    # Softmax 归一化
    attention_weights = F.softmax(scores, dim=-1)

    # 加权求和
    output = torch.matmul(attention_weights, value)

    return output, attention_weights

# 多头注意力
class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape

        # 投影并分割成多头
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 计算注意力
        attn_output, _ = scaled_dot_product_attention(q, k, v)

        # 合并多头
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, hidden_dim)

        # 输出投影
        output = self.out_proj(attn_output)
        return output
```

### 3.6 LoRA 微调

LoRA (Low-Rank Adaptation) 是一种高效的微调技术。

```python
from peft import LoraConfig, get_peft_model

# 定义 LoRA 配置
lora_config = LoraConfig(
    r=8,                    # LoRA 秩
    lora_alpha=16,          # 缩放因子
    target_modules=["q_proj", "v_proj"],  # 要应用 LoRA 的模块
    lora_dropout=0.1,
    bias="none"
)

# 应用 LoRA 到模型
model = get_peft_model(base_model, lora_config)

# 查看可训练参数
model.print_trainable_parameters()
# 输出：trainable params: 2.4M || all params: 2.5B || trainable%: 0.096
```

**优势：**
- 只训练少量参数（通常 < 1% 的原始参数）
- 保持预训练知识
- 可以快速适应新任务

---

## 准备工作

### 4.1 环境设置

```bash
# 安装 PyTorch
pip install torch torchvision torchaudio

# 安装 Transformers
pip install transformers

# 安装 LeRobot（包含 PI0, PI05, Wall-X）
pip install lerobot

# 安装额外依赖
pip install peft  # LoRA 微调
pip install accelerate  # 分布式训练
```

### 4.2 基本使用流程

```python
# 1. 导入必要的库
import torch
from transformers import AutoModel, AutoProcessor

# 2. 加载模型和处理器
model = AutoModel.from_pretrained("model_name")
processor = AutoProcessor.from_pretrained("model_name")

# 3. 准备输入数据
inputs = processor(
    images=image,
    text="pick up the cup",
    return_tensors="pt"
)

# 4. 推理
with torch.no_grad():
    outputs = model(**inputs)

# 5. 处理输出
action = outputs.action  # 具体取决于模型
```

### 4.3 调试技巧

```python
# 检查张量形状
print(f"Input shape: {inputs['pixel_values'].shape}")
print(f"Output shape: {outputs.last_hidden_state.shape}")

# 检查设备
print(f"Model device: {next(model.parameters()).device}")
print(f"Input device: {inputs['pixel_values'].device}")

# 检查数据类型
print(f"Model dtype: {next(model.parameters()).dtype}")

# 检查梯度
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f"{name}: requires_grad={param.requires_grad}")

# 内存使用
print(f"Allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
print(f"Reserved: {torch.cuda.memory_reserved() / 1e9:.2f} GB")
```

### 4.4 常见错误和解决方案

**错误 1：形状不匹配**
```python
# 错误
RuntimeError: mat1 and mat2 shapes cannot be multiplied (32x128 and 256x64)

# 解决：检查输入维度
print(f"Expected input dim: {model.config.hidden_size}")
print(f"Actual input dim: {input_tensor.shape[-1]}")
```

**错误 2：设备不匹配**
```python
# 错误
RuntimeError: Expected all tensors to be on the same device

# 解决：确保模型和数据在同一设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
inputs = {k: v.to(device) for k, v in inputs.items()}
```

**错误 3：内存不足**
```python
# 错误
RuntimeError: CUDA out of memory

# 解决方案：
# 1. 减小批次大小
batch_size = 8  # 从 32 减小到 8

# 2. 使用梯度累积
accumulation_steps = 4
for i, batch in enumerate(dataloader):
    loss = model(**batch).loss / accumulation_steps
    loss.backward()

    if (i + 1) % accumulation_steps == 0:
        optimizer.step()
        optimizer.zero_grad()

# 3. 使用混合精度训练
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()
with autocast():
    outputs = model(**inputs)
    loss = outputs.loss

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

---

## 下一步

现在您已经掌握了 PyTorch 和 Transformers 的基础知识，可以继续学习具体的模型：

1. **PI0 模型** (`01-pi0-model-deep-dive.md`)
   - 基于 PaliGemma 的视觉-语言-动作模型
   - Flow Matching 动作生成
   - 完整的代码实现分析

2. **PI05 模型** (`02-pi05-model-deep-dive.md`)
   - PI0 的改进版本
   - 新增特性和优化
   - 性能对比

3. **Wall-X 模型** (`03-wallx-model-deep-dive.md`)
   - 基于 Qwen2.5-VL 的跨embodiment控制
   - MoE 架构
   - 子任务生成机制

---

## 参考资源

- [PyTorch 官方文档](https://pytorch.org/docs/stable/index.html)
- [Transformers 官方文档](https://huggingface.co/docs/transformers)
- [LeRobot 文档](https://github.com/huggingface/lerobot)
- [Attention Is All You Need 论文](https://arxiv.org/abs/1706.03762)
- [LoRA 论文](https://arxiv.org/abs/2106.09685)
