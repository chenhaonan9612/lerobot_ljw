# PI0 vs PI05 完整对比分析

> 本文档整合了 PI0 和 PI05 两种策略的架构差异、数据流、以及相关技术原理解释。

---

## 目录

1. [核心区别概览](#一核心区别概览)
2. [模型结构差异](#二模型结构差异)
3. [State 处理方式](#三state-处理方式)
4. [Suffix 构造差异](#四suffix-构造差异)
5. [VLM 与 Expert 的交互层级](#五vlm-与-expert-的交互层级)
6. [时间步注入方式](#六时间步注入方式)
7. [Attention Mask 机制](#七attention-mask-机制)
8. [训练与推理流程](#八训练与推理流程)
9. [相关技术原理](#九相关技术原理)
   - RoPE 旋转位置编码
   - 多频率维度原理
   - Flow Matching 时间步
   - Embedding 缩放

---

## 一、核心区别概览

```
╔══════════════════════════════════════════════════════════════════╗
║                         PI0                                     ║
║                                                                 ║
║  prefix (VLM):  [图像tokens] + ["pick up cup\n"]               ║
║  suffix (Expert): [state_proj(s)] + [MLP(action⊕time)] × 50    ║
║  adaRMS: ✗                                                      ║
║  归一化: MEAN_STD                                               ║
║  tokenizer_max: 48                                              ║
║  State: 独立向量投影到 suffix                                   ║
╠══════════════════════════════════════════════════════════════════╣
║                         PI05                                    ║
║                                                                 ║
║  prefix (VLM):  [图像tokens] + ["Task:..State:127 64..\n"]     ║
║  suffix (Expert): [action_proj(action)] × 50                   ║
║  adaRMS: ✓  (time → MLP → 条件注入每层)                         ║
║  归一化: QUANTILES                                              ║
║  tokenizer_max: 200                                             ║
║  State: 离散化后编入语言 prompt                                  ║
╚══════════════════════════════════════════════════════════════════╝
```

**一句话总结**：
- **PI0**：state 作为独立向量投影到 suffix，时间步拼接到 action embedding
- **PI05**：state 离散化编入语言 prompt 让 VLM 理解，时间步通过 adaRMS 注入 Expert 每一层

---

## 二、模型结构差异

### 2.1 adaRMS 开关

```python
# PI0:  两个模型都不用 adaRMS
use_adarms=[False, False]
#           VLM     Expert

# PI05: Expert 启用 adaRMS
use_adarms=[False, True]
#           VLM     Expert ← 每层归一化都感知时间步 t
```

### 2.2 线性层差异

| 层名 | PI0 | PI05 |
|------|-----|------|
| state_proj | `Linear(32 → 1152)` | **无！** |
| action_in_proj | `Linear(32 → 1152)` | `Linear(32 → 1152)` |
| action_out_proj | `Linear(1152 → 32)` | `Linear(1152 → 32)` |
| time_mlp_in | `Linear(2×1152 → 1152)` | `Linear(1152 → 1152)` |
| time_mlp_out | `Linear(1152 → 1152)` | `Linear(1152 → 1152)` |

**关键差异**：
- PI0 的 `time_mlp_in` 接收 `action ⊕ time` 拼接后的 2×1152 维
- PI05 的 `time_mlp_in` 只处理 time（1152 维），输出作为 adaRMS 条件

### 2.3 归一化方式

```python
# PI0 config
normalization_mapping = {
    "STATE": NormalizationMode.MEAN_STD,     # 均值-标准差归一化
    "ACTION": NormalizationMode.MEAN_STD,
}

# PI05 config
normalization_mapping = {
    "STATE": NormalizationMode.QUANTILES,    # 分位数归一化 → [-1,1]
    "ACTION": NormalizationMode.QUANTILES,
}
```

---

## 三、State 处理方式

### 3.1 PI0：State 作为独立 Token

```python
# processor_pi0.py: embed_suffix
state_emb = self.state_proj(state)        # [B, 1, 1152]
# state: [B, 7] → pad → [B, 32] → Linear → [B, 1, 1152]

# suffix = [state_token, action_0, ..., action_49]
#           共 51 个 token
```

### 3.2 PI05：State 离散化编入文本

```python
# processor_pi05.py: Pi05PrepareStateTokenizerProcessorStep

# 1. 归一化到 [-1, 1]
state_normalized = (state - mean) / std   # [-1, 1] 范围

# 2. 离散化为 256 bins
discretized_states = np.digitize(
    state_normalized,
    bins=np.linspace(-1, 1, 257)[:-1]
) - 1
# 例: [0.3, -0.5, 0.1] → [165, 64, 140]

# 3. 编码成文本
state_str = " ".join(map(str, discretized_states))
# "165 64 140"

# 4. 拼入语言 prompt
full_prompt = f"Task: {cleaned_text}, State: {state_str};\nAction: "
# "Task: pick up cup, State: 165 64 140;\nAction: "

# 5. 通过 PaliGemma tokenizer 变成 prefix tokens
# 这些 token 被 VLM 处理
```

### 3.3 State 信息传递路径对比

```
╔═══ PI0: state 走"专线" ════════════════════════════════════╗
║                                                            ║
║  state [7维] → pad → [32维] → Linear → [1152维]           ║
║                                    ↓                      ║
║                          suffix token (1个)               ║
║                                    ↓                      ║
║              通过 attention 被 50 个 action token 读取     ║
║                                                            ║
║  优点: 精确的数值信息保留（连续值）                         ║
║  缺点: VLM 看不到 state                                   ║
╚════════════════════════════════════════════════════════════╝

╔═══ PI05: state 走"语言通道" ═════════════════════════════╗
║                                                            ║
║  state → 归一化 → 离散化 → 文本 → tokenizer → prefix    ║
║                                    ↓                      ║
║                 被 VLM 26层深度处理，与图像/任务融合        ║
║                                    ↓                      ║
║              通过 cross-segment attention 传给 action      ║
║                                                            ║
║  优点: VLM 能联合理解"手在哪+要做什么"                      ║
║  缺点: 离散化损失精度（256 bins）                           ║
╚════════════════════════════════════════════════════════════╝
```

---

## 四、Suffix 构造差异

### 4.1 PI0 的 embed_suffix

```python
def embed_suffix(self, state, noisy_actions, timestep):
    # 1. State 投影为 1 个 token
    state_emb = self.state_proj(state)        # [B, 1, 1152]

    # 2. Time 编码
    time_emb = create_sinusoidal_pos_embedding(
        timestep, 1152, min_period=0.004, max_period=4.0
    )                                          # [B, 1152]

    # 3. Action 编码
    action_emb = self.action_in_proj(actions)  # [B, 50, 1152]

    # 4. 拼接 action + time → MLP 融合
    action_time_emb = cat([action_emb, time_emb], dim=2)  # [B, 50, 2×1152]
    action_time_emb = self.action_time_mlp_in(action_time_emb)   # [B, 50, 1152]
    action_time_emb = silu(action_time_emb)
    action_time_emb = self.action_time_mlp_out(action_time_emb)  # [B, 50, 1152]

    # 5. adaRMS 条件 = None
    adarms_cond = None

    # suffix tokens: [state_token, action_token_0, ..., action_token_49]
    return state_emb, action_time_emb, adarms_cond
```

### 4.2 PI05 的 embed_suffix

```python
def embed_suffix(self, noisy_actions, timestep):
    # 注意: 没有 state 参数！state 已在语言 prompt 里

    # 1. Time 编码 → 独立 MLP → adaRMS 条件
    time_emb = create_sinusoidal_pos_embedding(
        timestep, 1152, min_period=0.004, max_period=4.0
    )                                          # [B, 1152]
    time_emb = self.time_mlp_in(time_emb)      # [B, 1152]
    time_emb = silu(time_emb)
    time_emb = self.time_mlp_out(time_emb)     # [B, 1152]
    time_emb = silu(time_emb)                 # 多一个激活！
    adarms_cond = time_emb                     # 给 Expert 的 adaRMS 用

    # 2. Action 编码（不和 time 拼接）
    action_emb = self.action_in_proj(actions)  # [B, 50, 1152]
    action_time_emb = action_emb               # 直接用，不融合 time

    # suffix tokens: [action_token_0, ..., action_token_49]
    # 没有 state token！
    return action_time_emb, adarms_cond
```

---

## 五、VLM 与 Expert 的交互层级

### 5.1 核心架构：双流共享注意力

```
┌──────────────────────────────────────────────────────────────────┐
│                   PaliGemmaWithExpertModel                      │
│                                                                  │
│  ┌──────────────────┐              ┌─────────────────────┐      │
│  │   VLM (PaliGemma)│              │  Expert (Gemma)     │      │
│  │   Gemma 2B       │              │  Gemma 300M         │      │
│  │   26 层 Transformer│            │  26 层 Transformer   │      │
│  └──────────────────┘              └─────────────────────┘      │
│                                                                  │
│           │                                 │                   │
│           │        共享 Self-Attention      │                   │
│           └──────────────┬───────────────────┘                   │
│                          ▼                                       │
│            Q、K、V 在序列维度上拼接后一起计算 Attention            │
└──────────────────────────────────────────────────────────────────┘
```

### 5.2 交互发生的层级

| 层级 | PI0 | PI05 | 是否共享交互 |
|------|-----|------|-------------|
| **Embedding 层** | SigLIP + token embed | 同 PI0 | ✗ 各自独立 |
| **Q/K/V 投影** | 各自的 q/k/v_proj | 同 PI0 | ✗ 各自独立 |
| **Q/K/V 拼接** | 序列维度拼接 | 同 PI0 | ✓ 交互点 1 |
| **Attention 计算** | 共享注意力 | 同 PI0 | ✓ **交互点 2（核心）** |
| **RoPE 位置编码** | VLM 的 rotary_emb | 同 PI0 | ✓ 共享 |
| **o_proj 输出投影** | 各自投影 | 同 PI0 | ✗ 各自独立 |
| **RMSNorm** | 标准 RMSNorm | VLM: 标准 / Expert: **adaRMS** | ✗ 各自独立 |
| **MLP (FFN)** | 各自的 MLP | 同 PI0 | ✗ 完全独立 |
| **残差连接** | 各自的残差 | 同 PI0 | ✗ 各自独立 |

### 5.3 每层交互详细流程

```python
# compute_layer_complete() - 第 0 层到第 25 层
for layer_idx in range(26):  # 26 层 Transformer

    # ============ 步骤1: 各自独立计算 Q、K、V ============
    for i, hidden_states in enumerate([prefix, suffix]):
        layer = models[i].layers[layer_idx]  # VLM layer 或 Expert layer

        # 归一化（各自独立）
        hidden_states, gate = layernorm_forward(
            layer.input_layernorm,
            hidden_states,
            adarms_cond[i]  # PI05: VLM=None, Expert=time_emb
        )

        # 投影为 Q、K、V（各自独立）
        query = layer.self_attn.q_proj(hidden_states)
        key   = layer.self_attn.k_proj(hidden_states)
        value = layer.self_attn.v_proj(hidden_states)

    # ============ 步骤2: 拼接 Q、K、V（交互点 1）============
    query_states = torch.cat([Q_vlm, Q_expert], dim=2)  # 序列维度拼接
    key_states   = torch.cat([K_vlm, K_expert], dim=2)
    value_states = torch.cat([V_vlm, V_expert], dim=2)
    # 形状: [B, num_heads, prefix_tokens + suffix_tokens, head_dim]

    # ============ 步骤3: 共享 RoPE ============
    cos, sin = rotary_emb(position_ids)
    query_states, key_states = apply_rotary_pos_emb(...)

    # ============ 步骤4: 共享 Attention 计算（交互点 2）=======
    att_output = attention_forward(
        query_states,  # 包含 VLM 和 Expert 的 Q
        key_states,    # 包含 VLM 和 Expert 的 K
        value_states,  # 包含 VLM 和 Expert 的 V
        attention_mask # 控制 prefix ↔ suffix 可见性
    )
    # 一次性计算所有 token 之间的 attention：
    # - prefix tokens ↔ prefix tokens (VLM 内部)
    # - suffix tokens → prefix tokens (Expert 看 VLM)
    # - suffix tokens ↔ suffix tokens (Expert 内部)

    # ============ 步骤5: 分离输出 ============
    att_output_vlm   = att_output[:, :prefix_len, :]   # 给 VLM
    att_output_expert = att_output[:, prefix_len:, :]   # 给 Expert

    # ============ 步骤6: 各自独立的后处理 ============
    for i in [0, 1]:  # VLM, Expert
        # 各自的 o_proj
        out = layer.self_attn.o_proj(att_output各自的)

        # 各自的残差 + post_norm + MLP + 残差
        out = residual_connection(out)
        out = post_layernorm(out, adarms_cond[i])  # PI05 Expert 有条件
        out = layer.mlp(out)  # ← 独立 MLP，不共享！
        out = residual_connection(out)
```

### 5.4 图解单层交互

```
┌──────────────────────────────────────────────────────────────┐
│ Layer N (VLM)              Layer N (Expert)                  │
│                                                              │
│  prefix_hidden              suffix_hidden                     │
│       │                         │                            │
│       ▼                         ▼                            │
│  ┌─────────┐              ┌─────────┐                        │
│  │  RMSNorm│              │adaRMSNorm│ ← PI05: Expert 有条件  │
│  └────┬────┘              └────┬────┘                        │
│       │                         │                            │
│       ▼                         ▼                            │
│  ┌─────────────────────────────────────────┐                │
│  │         各自独立计算 Q、K、V              │                │
│  │  q_proj_vlm  k_proj_vlm  v_proj_vlm      │                │
│  │  q_proj_exp  k_proj_exp  v_proj_exp      │                │
│  └─────────────────────────────────────────┘                │
│       │         │            │         │                     │
│       └─────────┴────────────┴─────────┘                     │
│                         │                                     │
│                         ▼                                     │
│              ┌─────────────────┐                              │
│              │  拼接 Q、K、V     │  ← 交互点 1                 │
│              │  [Q_vlm │ Q_exp] │                              │
│              └────────┬────────┘                              │
│                       │                                       │
│                       ▼                                       │
│              ┌─────────────────┐                              │
│              │  共享 Attention │  ← 交互点 2（核心！）          │
│              │  att(Q_all,     │                              │
│              │       K_all,    │                              │
│              │       V_all)    │                              │
│              └────────┬────────┘                              │
│                       │                                       │
│                       ▼                                       │
│              ┌─────────────────┐                              │
│              │  分离输出        │  ← 交互点 3                 │
│              │  out_vlm, out_exp│                              │
│              └────────┬────────┘                              │
│          ┌───────────┴───────────┐                           │
│          ▼                       ▼                           │
│    ┌──────────┐            ┌──────────┐                      │
│    │ o_proj   │            │ o_proj   │                      │
│    └─────┬────┘            └─────┬────┘                      │
│          │                      │                            │
│          ▼                      ▼                            │
│    ┌──────────┐            ┌──────────┐                      │
│    │残差+norm │            │残差+norm │                      │
│    └─────┬────┘            └─────┬────┘                      │
│          │                      │                            │
│          ▼                      ▼                            │
│    ┌──────────┐            ┌──────────┐                      │
│    │  MLP     │            │  MLP     │  ← 完全独立，不共享   │
│    └──────────┘            └──────────┘                      │
│          │                      │                            │
│          ▼                      ▼                            │
│    ┌──────────┐            ┌──────────┐                      │
│    │残差连接   │            │残差连接   │                      │
│    └──────────┘            └──────────┘                      │
└──────────┼──────────────────────┼──────────────────────────────┘
           │                      │
           ▼                      ▼
       prefix_out             suffix_out
           │                      │
           └──────────┬───────────┘
                      │
                      ▼
            进入下一层 (Layer N+1)
```

### 5.5 信息流动方向

```
Prefix (VLM)         Suffix (Expert)
    │                     │
    │                     │
    ├─→ Self-Attention ──→│  Expert 可以 attend to VLM
    │     (共享计算)        │  读取图像/语言/状态理解
    │                     │
    │←─────────────────────│  VLM 不能 attend to Expert
    │   (因果性保护)        │  (prefix→suffix 被禁止)
    │                     │
    ├─→ 独立 MLP →───────→│  两者 MLP 完全独立
    │                     │
```

### 5.6 关键要点

1. **只在 Attention 阶段共享**：Q、K、V 拼接后一起计算 attention
2. **MLP 完全独立**：VLM 和 Expert 有各自的前馈网络
3. **单向信息流**：Expert 可以看 VLM，但 VLM 不能看 Expert（通过 mask 控制）
4. **adaRMS 仅影响 Expert**：PI05 中时间步条件只注入到 Expert 的归一化层

### 5.7 为什么这样设计？

```
VLM (2B 参数):  专注理解"场景+任务"
                经过大量预训练，有强大的视觉-语言理解能力

Expert (300M):  专注生成"动作序列"
                接收 VLM 的高级理解 + state 信息，输出精细控制

共享 Attention:  让 Expert 能直接访问 VLM 处理后的视觉-语言表征
独立 MLP:       保持两个模型各自的功能专一性
```

---

## 六、时间步注入方式

### 5.1 PI0：时间信息混入 Action Embedding

```
time_emb (1152维)
       │
action_emb (1152维)
       │
       ├─ cat → [2304维] → MLP → [1152维]
       │                      ↓
       └─────────────────── 融合后的 action token

时间信息"混"在每个 action token 的表示中
但 Expert 的归一化层不知道当前是什么 t
```

### 5.2 PI05：时间通过 adaRMS 注入每层

```
time_emb (1152维)
       │
       ▼
time_mlp_in → SiLU → time_mlp_out → SiLU
       │
       ▼
adarms_cond (1152维)
       │
       ▼
Expert Layer 1: RMSNorm(x) × (1 + adarms_cond)
Expert Layer 2: RMSNorm(x) × (1 + adarms_cond)
...
Expert Layer N: RMSNorm(x) × (1 + adarms_cond)

时间信息影响整个网络的行为模式
```

### 5.3 adaRMS 的作用

```python
# 标准 RMSNorm
output = x / rms(x) * γ          # γ 是固定的可学习参数

# adaRMSNorm (adaptive)
output = x / rms(x) * γ * (1 + adarms_cond)
#                              ↑ 这个随 t 变化！
```

| t 值 | adarms_cond | 效果 |
|-----|-------------|------|
| t ≈ 1.0 (纯噪声) | 较大 | (1 + 大值) → 特征放大 → 大胆调整 |
| t ≈ 0.5 (半噪声) | 中等 | 适度修正 |
| t ≈ 0.1 (快干净) | 较小 | (1 + 小值) ≈ 1 → 轻微微调 |

---

## 七、Attention Mask 机制

### 6.1 分段因果注意力

```python
def make_att_2d_masks(pad_masks, att_masks):
    cumsum = torch.cumsum(att_masks, dim=1)
    # 例: att_masks = [0, 0, 0, 0, 1, 1]
    #     cumsum =   [0, 0, 0, 0, 1, 2]

    # 规则: cumsum[key] <= cumsum[query] 才能 attend
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks
```

### 6.2 PI05 的 Mask 结构

训练时（完整 762 tokens）：

```
                          key (被看的一方)
                    ┌──── prefix 712 ────┬── suffix 50 ──┐
                    │                    │               │
query          prefix│    prefix→prefix   │ prefix→suffix │
(看别人的一方)  712  │    ✓ 双向注意力     │    ✗ 禁止!    │
                    │    (VLM内部互相看)   │  (因果性)     │
                    ├────────────────────┼───────────────┤
               suffix│   suffix→prefix   │ suffix→suffix │
                50   │    ✓ 可以看        │  ✓ 双向注意力  │
                    │   (需要理解图像/语言) │  (动作互看)   │
                    └────────────────────┴───────────────┘
```

推理时（KV Cache，只有 suffix 50 tokens 作为 query）：

```
                          key
                    ┌── prefix 712 (缓存) ──┬── suffix 50 (当前) ──┐
                    │                       │                     │
query          suffix│  suffix→prefix        │  suffix→suffix       │
(只有suffix)    50   │  [1, 50, 712]         │  [1, 50, 50]        │
                    │  所有 prefix 真实token │  双向注意力          │
                    └───────────────────────┴─────────────────────┘
                    ├──────────── 拼接 → [1, 50, 762] ────────────┤
```

---

## 八、训练与推理流程

### 7.1 Flow Matching 训练

```python
# 1. 采样时间 t 和噪声
noise = sample_noise([B, 50, 32])          # 标准正态分布
time = sample_time(B)                       # Beta 分布，映射到 [0, 1]

# 2. 构造带噪动作（线性插值）
time_expanded = time[:, None, None]         # [B, 1, 1]
x_t = time_expanded * noise + (1 - time_expanded) * actions
# t=0 → x_t = actions (干净)
# t=1 → x_t = noise (纯噪声)

# 3. 计算真实速度（ground truth）
u_t = noise - actions                       # 从干净 → 噪声的方向

# 4. 模型预测速度
v_t = model.forward(x_t, time)

# 5. MSE Loss
loss = F.mse_loss(u_t, v_t)
```

### 7.2 推理时的去噪

```python
# 从纯噪声开始
x_t = noise  # t=1.0

# 欧拉积分去噪
dt = -1.0 / num_steps  # 负数，因为 t 从 1 → 0
for step in range(num_steps):
    t = 1.0 + step * dt  # 1.0, 0.9, 0.8, ..., 0.1
    v_t = model(x_t, t)  # 预测速度场
    x_t = x_t + dt * v_t # 往干净方向走一步

# x_t 就是预测的动作
```

**为什么 dt 是负数？**

```
训练时定义的路径:    干净数据 x₀ ──────────→ 纯噪声 x₁
                    t=0                      t=1

推理时要走的方向:    纯噪声 x₁ ──────────→ 干净数据 x₀
                    t=1                      t=0

t 从 1 走到 0 → 在数轴上往左走 → dt < 0
```

### 7.3 Expert 输出处理

```python
# PI0 和 PI05 通用

# 1. Expert 输出 [B, 51 或 50, 1152]
#    PI0: 51 个 token (1 state + 50 action)
#    PI05: 50 个 token (只有 action)

# 2. 取后 50 个（PI0 会丢弃 state_out）
suffix_out = suffix_out[:, -50:, :]  # [B, 50, 1152]

# 3. 投影回动作空间
actions_pred = action_out_proj(suffix_out)  # [B, 50, 32]

# 4. 截断到真实维度
actions_pred = actions_pred[:, :, :7]  # [B, 50, 7]
```

---

## 九、相关技术原理

### 8.1 RoPE 旋转位置编码

**核心思想**：把向量的每一对维度看成一个二维平面上的点，按位置做旋转。

```python
# 二维情况
R(mθ) = [cos(mθ)  -sin(mθ)]
        [sin(mθ)   cos(mθ)]

x^{(m)} = R(mθ) · x
```

**关键性质**：
```
(R(mθ)q)ᵀ (R(nθ)k) = qᵀ R((n-m)θ)k
```

注意力分数只依赖 **相对位置** `n-m`。

**高维扩展**：
```python
# d 维向量，两两分组
(x₁, x₂), (x₃, x₄), (x₅, x₆), ...

每一对用不同频率:
θᵢ = 10000^(-2i/d)

第 i 对在位置 m 的旋转角度 = m · θᵢ
```

### 8.2 多频率维度

```
第 0 对:  θ₀ = 1        转得最快  →  短尺（毫米级）
第 1 对:  θ₁ = 0.01     转得较快  →  厘米尺
第 2 对:  θ₂ = 0.0001   转得较慢  →  米尺
第 3 对:  θ₃ = 0.000001 转得最慢  →  千米尺

高频维度: 对短距离敏感（区分隔1个vs隔3个）
低频维度: 对长距离敏感（区分隔100个vs隔1000个）

多个频率叠加 → 能感知所有距离尺度
```

### 8.3 时间步编码（正弦余弦）

```python
def create_sinusoidal_pos_embedding(time, dimension, min_period, max_period):
    fraction = linspace(0, 1, dimension // 2)  # [0, 0.008, ..., 1]
    period = min_period * (max_period / min_period) ** fraction
    # period: 0.004 ─────指数增长──────→ 4.0

    sin_input = 2π / period * time
    return cat([sin(sin_input), cos(sin_input)])
```

与 RoPE 类似，用多频率正弦余弦把标量 t 展开成高维向量。

### 8.4 Embedding 缩放

```python
# 词嵌入为什么要乘 √d_model？
scaled_emb = embedding × √d_model
```

**原因**：
- Embedding 初始值方差 = 1/d（标准差 ≈ 0.04）
- 位置编码值域 = [-1, 1]
- 直接相加，embedding 会被位置编码淹没

乘以 √d 后方差变为 1，两者量级匹配。

```
缩放前: embedding ~0.04, pos_enc ~0.5 → 相加后主要是位置编码
缩放后: embedding ~1.0,  pos_enc ~0.5 → 相加后两者都有贡献
```

---

## 附录：文件路径参考

```
src/lerobot/policies/pi0/
├── modeling_pi0.py      # PI0 核心模型
├── configuration_pi0.py # PI0 配置
└── processor_pi0.py     # PI0 数据处理

src/lerobot/policies/pi05/
├── modeling_pi05.py     # PI05 核心模型
├── configuration_pi05.py# PI05 配置
└── processor_pi05.py    # PI05 数据处理

src/lerobot/policies/pi_gemma.py
└── PaliGemmaWithExpertModel  # 共用的 VLM + Expert 架构
```

---

## 总结

| 方面 | PI0 | PI05 |
|------|-----|------|
| **State 位置** | suffix 独立 token | prefix 语言文本 |
| **State 表示** | 连续向量（高精度） | 离散文本（256 bins） |
| **VLM 可见 State** | ✗ | ✓ |
| **时间步注入** | 拼接到 action embedding | adaRMS 条件注入 |
| **adaRMS** | ✗ | ✓ (仅 Expert) |
| **VLM-Expert 交互** | 共享 Attention | 共享 Attention |
| **MLP** | 完全独立 | 完全独立 |
| **Suffix 长度** | 51 tokens | 50 tokens |
| **Tokenizer 长度** | 48 | 200 |
| **归一化** | MEAN_STD | QUANTILES |

**设计理念差异**：
- **PI0**：state 作为精确数值直接给 Expert，VLM 专注语义理解
- **PI05**：state 通过语言让 VLM 也理解状态，实现视觉-语言-状态的联合推理

**VLM 与 Expert 交互**：
- **共享点**：每层 Transformer 的 Self-Attention 计算（Q/K/V 拼接后一起计算）
- **独立点**：Embedding、Q/K/V 投影、MLP、归一化（除 PI05 Expert 的 adaRMS）、残差连接
- **信息流向**：Expert → VLM（单向），Expert 可以 attend to VLM 的 prefix tokens
