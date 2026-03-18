# PI0_fast 模型详解

> 本文档整合了 PI0_fast 的架构设计、FAST tokenization 原理、训练推理流程，以及与 PI0/PI05 的对比。

---

## 目录

1. [PI0_fast 与 PI0/PI05 的根本区别](#一pi0_fast-与-pi0pi05-的根本区别)
2. [模型架构](#二模型架构)
3. [FAST 动作 Tokenization](#三fast-动作-tokenization)
4. [DCT 离散余弦变换原理](#四dct-离散余弦变换原理)
5. [输入构造与 Attention Mask](#五输入构造与-attention-mask)
6. [训练过程](#六训练过程)
7. [推理过程](#七推理过程)
8. [Embedding × √d 缩放原理](#八embedding--d-缩放原理)
9. [关键配置参数](#九关键配置参数)
10. [完整数据流](#十完整数据流)
11. [文件路径参考](#十一文件路径参考)

---

## 一、PI0_fast 与 PI0/PI05 的根本区别

| 维度 | PI0/PI05 | PI0_fast |
|------|----------|----------|
| **动作表示** | 连续向量 (flow matching) | 离散 token (FAST tokenization) |
| **模型结构** | VLM + Action Expert 双流 | 仅 VLM 单流（无独立 Expert） |
| **训练目标** | MSE 损失（预测速度场） | 交叉熵损失（next-token prediction） |
| **推理方式** | 10 步 ODE 迭代去噪 | 自回归逐 token 生成 |
| **时间条件** | 有（sinusoidal → MLP → adaRMS） | 无（不需要时间步） |
| **state 处理** | PI0: 向量投影; PI05: 文本离散化 | 文本离散化（同 PI05） |

核心思想变化：PI0/PI05 把动作生成看成一个**连续去噪过程**，PI0_fast 把动作生成看成一个**语言建模过程**——和 GPT 生成文字一样，逐个 token 自回归地生成动作。

---

## 二、模型架构

### 2.1 整体结构：仅 VLM，无 Expert

```python
# modeling_pi0_fast.py
class PI0FastPytorch(nn.Module):
    def __init__(self, config):
        self.paligemma_with_expert = PI0FastPaliGemma(
            paligemma_config,
            use_adarms=[False, True],  # VLM 不用 adaRMS
            precision=config.dtype,
        )
        # 注意：没有 action_in_proj, action_out_proj, action_time_mlp_in
        # 没有 time_mlp, 没有任何 flow matching 相关组件
```

对比 PI0/PI05：
- **PI0** 有 `PaliGemmaWithExpertModel` 包含独立的 Expert Gemma 300M
- **PI05** 有 `PaliGemmaWithExpertModel` 包含独立的 Expert Gemma 300M + adaRMS
- **PI0_fast** 只有 `PI0FastPaliGemma`，内部就是一个 `PaliGemmaForConditionalGenerationWithPiGemma`，**没有独立的 Expert 模型**

### 2.2 PI0FastPaliGemma 的 forward

```python
class PI0FastPaliGemma(nn.Module):
    def forward(self, attention_mask, position_ids, past_key_values,
                inputs_embeds, use_cache, adarms_cond):
        # inputs_embeds[1] is always None（没有 suffix/expert）
        if inputs_embeds[1] is None:
            prefix_output = self.paligemma.model.language_model.forward(
                inputs_embeds=inputs_embeds[0],  # 所有 token 统一输入
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
            suffix_output = None
        return [prefix_output, suffix_output], prefix_past_key_values
```

关键点：`inputs_embeds` 传入的是 `[all_embeddings, None]`，只走 VLM 的语言模型路径。没有双流交互、没有 suffix、没有 Expert。所有 token（图像、语言、动作）统一在 VLM 的 Gemma 2B 中处理。

---

## 三、FAST 动作 Tokenization

FAST（Fine-grained Action STream）的核心是将连续动作序列转化为离散 token 序列。

### 3.1 编码流程（Processor 阶段）

```python
# processor_pi0_fast.py 的预处理流水线
input_steps = [
    RenameObservationsProcessorStep(...),
    AddBatchDimensionProcessorStep(),
    NormalizerProcessorStep(...),    # 归一化 state 和 action
    Pi0FastPrepareStateAndLanguageTokenizerProcessorStep(...),  # state 离散化 + 语言拼接
    TokenizerProcessorStep(...),      # PaliGemma tokenizer 处理语言 prompt
    ActionTokenizerProcessorStep(     # ★ FAST 动作 tokenizer
        action_tokenizer_name="lerobot/fast-action-tokenizer",
        max_action_tokens=256,
        fast_skip_tokens=128,
        paligemma_tokenizer_name="google/paligemma-3b-pt-224",
    ),
    DeviceProcessorStep(...),
]
```

#### 3.1.1 State 离散化（与 PI05 完全相同）

```python
class Pi0FastPrepareStateAndLanguageTokenizerProcessorStep:
    def __call__(self, transition):
        # state 已经被 NormalizerProcessorStep 归一化到 [-1, 1]
        state_np = state.cpu().numpy()
        discretized_states = np.digitize(state_np, bins=np.linspace(-1, 1, 257)[:-1]) - 1
        # 例如: [128, 64, 192, ...]  (每个维度变成 0-255 的整数)

        # 拼成文本 prompt
        full_prompt = f"Task: {cleaned_text}, State: {state_str};\n"
        # 例如: "Task: pick up the cup, State: 128 64 192 ...;\n"
```

注意与 PI05 的微妙区别：PI05 的 prompt 结尾是 `"Action: "`（因为 PI05 用 flow matching 生成连续动作），而 PI0_fast 的结尾是 `";\n"`。`"Action: "` 前缀由 FAST tokenizer 在动作 token 编码时自动添加。

#### 3.1.2 FAST 动作 Token 编码

`ActionTokenizerProcessorStep` 的处理：

1. **连续动作 → DCT 变换**：对 `(chunk_size, action_dim)` 维的动作序列做离散余弦变换 (DCT)，得到频域系数
2. **DCT 系数 → 量化**：将系数缩放、量化为整数
3. **量化整数 → BPE token**：用 BPE tokenizer 将整数序列编码为 token IDs
4. **映射到 PaliGemma 词汇表**：通过 `fast_skip_tokens` 偏移映射到 PaliGemma 的 token 空间

#### 3.1.3 Token 映射公式

```python
# 编码：动作 token ID → PaliGemma token ID
paligemma_token_id = paligemma_vocab_size - 1 - fast_skip_tokens - action_token_id

# 解码：PaliGemma token ID → 动作 token ID
action_token_id = paligemma_vocab_size - 1 - fast_skip_tokens - paligemma_token_id
```

从词汇表末尾往前映射，因为 PaliGemma 词汇表末尾是未使用的保留位置，不会和正常语言 token 冲突。`fast_skip_tokens=128` 跳过最后 128 个位置。

#### 3.1.4 训练时的完整 token 序列

```python
# ActionTokenizerProcessorStep._tokenize_action 中：
tokens = torch.cat([
    torch.tensor([bos_id]),                              # BOS
    paligemma_tokenizer.encode("Action: "),              # 前缀
    _act_tokens_to_paligemma_tokens(fast_tokens),        # 动作 token
    paligemma_tokenizer.encode("|"),                      # 结束标记
])
# padding 到 max_action_tokens=256
```

### 3.2 解码流程（推理时）

```python
def detokenize_actions(self, tokens, action_horizon, action_dim):
    # 1. PaliGemma token IDs → token 字符串
    decoded_tokens = paligemma_tokenizer.convert_ids_to_tokens(seq.tolist())

    # 2. 移除 "Action: " 前缀和 "|" 结束标记

    # 3. token 字符串 → PaliGemma token IDs → action token IDs
    action_tokens = self._paligemma_tokens_to_act_tokens(raw_action_token)

    # 4. action token IDs → BPE 解码 → DCT 系数
    decoded_tokens = self.action_tokenizer.bpe_tokenizer.decode(token)
    decoded_dct_coeff = np.array(list(map(ord, decoded_tokens))) + self.action_tokenizer.min_token

    # 5. DCT 逆变换 → 连续动作
    actions = idct(decoded_dct_coeff / self.action_tokenizer.scale, axis=0, norm="ortho")
    # 输出 shape: (chunk_size, action_dim)
```

### 3.3 编解码总结

```
连续动作 (50, action_dim)
  ↓ DCT
频域系数 (50, action_dim)  ← 低频大、高频≈0
  ↓ × scale + 量化取整
整数序列 [5, 12, 3, 7, ...]  长度≤350
  ↓ BPE 编码（合并频繁对）
action token IDs [0, 42, 7, ...]  长度更短（压缩）
  ↓ 加前缀/后缀
[BOS, "Action", ":", act_t0, act_t1, ..., "|"]
  ↓ _act_tokens_to_paligemma_tokens
PaliGemma token IDs [2, 1, 3, 257023, 256981, ..., 4]
  ↓ padding 到 max_action_tokens=256
最终 token 序列 (256,)  → 送入模型

推理时反向：
PaliGemma IDs → 移除前缀 → 反偏移 → BPE decode → 反量化 → iDCT → 连续动作
```

---

## 四、DCT 离散余弦变换原理

### 4.1 核心思想：用余弦波叠加来表示信号

任何一段信号，都可以分解为若干个**不同频率的余弦波**的叠加。DCT 的输出就是：**每个频率的余弦波需要多大的幅度，才能叠加出原始信号**。

```
频率0（直流）: ─────────────  完全水平，代表均值
频率1（低频）: ╭───╮           缓慢起伏一次
频率2（中频）: ╭─╮╭─╮         起伏两次
频率3（高频）: ╭╮╭╮╭╮         快速抖动
```

### 4.2 数字计算示例

取 4 个时间步的信号：`x = [1.0, 2.0, 3.0, 4.0]`

DCT-II 公式（`norm="ortho"` 版本）：

$$X[k] = \alpha_k \sum_{n=0}^{N-1} x[n] \cdot \cos\left(\frac{\pi k (2n+1)}{2N}\right)$$

其中 $\alpha_0 = \sqrt{1/N}$，$\alpha_{k>0} = \sqrt{2/N}$，$N=4$。

**k=0（直流分量，代表均值）：**

```
X[0] = √(1/4) × (1×cos(0) + 2×cos(0) + 3×cos(0) + 4×cos(0))
     = 0.5 × (1 + 2 + 3 + 4)
     = 5.0
```

**k=1（最低频余弦波）：**

```
X[1] = √(2/4) × (1×cos(22.5°) + 2×cos(67.5°) + 3×cos(112.5°) + 4×cos(157.5°))
     = 0.707 × (0.924 + 0.766 - 1.149 - 3.696)
     = -2.23
```

**k=2, k=3（更高频）：**

```
X[2] ≈ 0.0    ← 接近零
X[3] ≈ -0.16  ← 很小
```

结果：

```
原始:  [1.0,  2.0,  3.0,  4.0]
DCT:   [5.0, -2.23, 0.0, -0.16]
         ↑      ↑     ↑     ↑
       直流   低频  中频  高频
       (大)   (中)  (≈0) (≈0)
```

**能量集中在前两个系数，后两个接近零。**

### 4.3 为什么平滑信号的高频系数接近零？

```
信号: [1, 2, 3, 4]  ← 匀速上升，没有抖动

高频余弦波:  +1 -1 +1 -1  ← 快速震荡

把高频波乘到信号上再求和:
  1×(+1) + 2×(-1) + 3×(+1) + 4×(-1)
= 1 - 2 + 3 - 4 = -2  ← 正负相消，结果很小
```

如果信号本身也在快速抖动，正负就不会相消，高频系数就会很大。**平滑信号 = 高频系数小**。

### 4.4 机器人动作的实际情况

```
关节角度 (50步):
[0.10, 0.12, 0.15, 0.17, 0.20, ..., 0.45]  ← 缓慢平滑变化

DCT 后 (50个系数):
[大,     大,     中,     小,   ..., ≈0    ]
  ↑前几个系数包含了几乎全部信息↑    ↑后面的可以丢弃↑
```

前 10-20 个 DCT 系数就能重建出 95% 以上的精度。

### 4.5 量化：浮点 → 整数

```python
scale = 100  # 假设
quantized = round(dct_coeff * scale)

5.0   × 100 → 500
-2.23 × 100 → -223
0.0   × 100 → 0
-0.16 × 100 → -16
```

负数处理：加偏移量 `min_token` 使所有数变正，然后当作字符的 ASCII 码处理。

### 4.6 BPE：整数序列 → 更少的 token

把量化后的整数序列展平（50步 × 7维 = 350个整数），然后 BPE 合并频繁出现的相邻对：

```
整数序列: [1000, 277, 500, 277, 500, 277, 500, 484, ...]
                  ↑↑↑↑↑↑↑  "277, 500" 频繁出现

BPE 合并 "277,500" → 新 token T_88
合并后: [1000, T_88, T_88, T_88, 484, ...]
```

BPE 在大量机器人动作数据上**预先训练**好，学到了哪些整数组合最常见。

### 4.7 iDCT 逆变换

DCT 是可逆的。保留所有系数时 iDCT 能**完美还原**原始信号。丢掉高频系数后还原有轻微误差，但因为那些系数本来就≈0，误差很小。

### 4.8 各步骤作用总结

| 步骤 | 作用 | 类比 |
|------|------|------|
| DCT | 把平滑动作的能量集中到少数低频系数 | JPEG 图片压缩 |
| 量化 | 浮点 → 整数，使 BPE 可以处理 | MP3 音频量化 |
| BPE | 压缩重复模式，减少 token 数量 | 文字压缩 |
| 词汇表映射 | 复用 PaliGemma 的 embedding 层 | 无需额外参数 |

---

## 五、输入构造与 Attention Mask

### 5.1 输入序列拼接（embed_prefix_fast）

训练时，模型输入是一个统一拼接的序列：

```
[Image_tokens | Language_tokens | FAST_action_tokens]
```

```python
def embed_prefix_fast(self, images, img_masks, tokens, masks,
                      fast_action_tokens, fast_action_masks):
    embs = []
    # 1. 图像 → SigLIP → 投影 → image_embs
    for img, img_mask in zip(images, img_masks):
        img_emb = self.paligemma_with_expert.embed_image(img)
        embs.append(img_emb)

    # 2. 语言 token → embed_tokens → × √d_model → lang_embs
    lang_emb = self.paligemma_with_expert.embed_language_tokens(tokens)
    lang_emb = lang_emb * math.sqrt(lang_emb_dim)
    embs.append(lang_emb)

    # 3. FAST 动作 token → embed_tokens → × √d_model → fast_embs
    #   （训练时有，推理时逐步生成）
    if fast_action_tokens is not None:
        fast_emb = self.paligemma_with_expert.embed_language_tokens(fast_action_tokens)
        fast_emb = fast_emb * math.sqrt(fast_emb_dim)
        embs.append(fast_emb)

    embs = torch.cat(embs, dim=1)
    att_masks = self._create_custom_attention_mask_fast(segments, pad_masks, bsize)
    return embs, pad_masks, att_masks, total_t_images, num_fast_embs
```

关键：FAST 动作 token 和语言 token **共用同一个 embedding 层**（`embed_tokens`），因为 FAST token 已经映射到了 PaliGemma 词汇表空间。

### 5.2 Attention Mask 规则

```python
def _create_custom_attention_mask_fast(self, att_mask_segments, pad_masks, bsize):
    # Image + Language: 双向互相可见
    # FAST tokens → Image/Language: 单向可见（FAST 能看到 Image 和 Language）
    # FAST tokens → FAST tokens: 因果（causal，下三角）
```

可视化（行=query，列=key，✓=可见）：

```
              Image   Language   FAST₁  FAST₂  FAST₃
Image          ✓        ✓         ✗      ✗      ✗
Language       ✓        ✓         ✗      ✗      ✗
FAST₁          ✓        ✓         ✓      ✗      ✗
FAST₂          ✓        ✓         ✓      ✓      ✗
FAST₃          ✓        ✓         ✓      ✓      ✓
```

- **Image 和 Language** 之间完全双向可见（前缀条件部分）
- **FAST token** 可以看到所有 Image 和 Language token
- **FAST token 之间是因果的**：FAST₂ 只能看到 FAST₁ 和自己

这和标准语言模型的 prefill+causal decode 一致：图像+语言是"已知上下文"（bidirectional prefill），动作 token 是"要生成的序列"（causal decode）。

### 5.3 与 PI0/PI05 Attention Mask 的对比

| 模型 | Prefix 内部 | Suffix/FAST 内部 | Suffix→Prefix | Prefix→Suffix |
|------|------------|-----------------|---------------|---------------|
| PI0/PI05 | 双向 | 双向 | ✓ 可见 | ✗ 禁止 |
| PI0_fast | 双向 | **因果** | ✓ 可见 | ✗ 禁止 |

PI0_fast 的 FAST token 之间是因果的（下三角），因为需要做 next-token prediction。PI0/PI05 的 suffix 之间是双向的，因为 flow matching 不需要因果性。

---

## 六、训练过程

### 6.1 前向传播 + 损失计算

```python
def forward(self, images, img_masks, tokens, masks,
            fast_action_tokens, fast_action_masks):
    # 1. 拼接所有 embedding（图像 + 语言 + FAST 动作 tokens）
    prefix_embs, prefix_pad_masks, prefix_att_masks, _, num_fast_embs = \
        self.embed_prefix_fast(images, img_masks, tokens, masks,
                              fast_action_tokens, fast_action_masks)

    # 2. position_ids = cumsum(pad_mask) - 1
    position_ids = torch.cumsum(input_pad_masks, dim=1) - 1

    # 3. 过 VLM（Gemma 2B）
    (prefix_out, _), _ = self.paligemma_with_expert.forward(
        inputs_embeds=[input_embs, None],  # 没有 Expert
        use_cache=False,
    )

    # 4. 提取 FAST 区域的 hidden states → lm_head 得到 logits
    lm_head = self.paligemma_with_expert.paligemma.lm_head
    fast_hidden = prefix_out[:, -fast_targets.shape[1]:, :]
    fast_logits = lm_head(fast_hidden)  # (B, num_fast_tokens, vocab_size)

    # 5. 左移 logits / 右移 targets（标准 next-token prediction）
    fast_logits = fast_logits[:, :-1, :]  # logits[i] 预测 target[i+1]
    fast_targets = fast_targets[:, 1:]    # 第一个 target 没有对应的预测

    # 6. Cross-Entropy Loss（带 mask）
    loss = CrossEntropyLoss(reduction="none")(logits_flat, targets_flat)
    masked_loss = loss * fast_action_masks.float()
    final_loss = masked_loss.sum() / fast_action_masks.sum().clamp(min=1)
```

### 6.2 与 PI0/PI05 训练的对比

| 维度 | PI0/PI05 | PI0_fast |
|------|----------|----------|
| 模型输入 | prefix(图像+语言) + suffix(噪声动作+时间步) | 统一序列(图像+语言+FAST token) |
| 模型输出 | 连续向量 → action_out_proj → 预测速度场 | 离散 logits → lm_head → next-token |
| 损失函数 | `MSE(predicted_velocity, target_velocity)` | `CrossEntropy(logits, target_token)` |
| 损失计算位置 | suffix 的动作区域 | FAST token 区域 |

### 6.3 Next-Token Prediction 原理

传统语言建模：

```
输入:  [The, cat, sat, on]
目标:  [cat, sat, on, mat]
logits[0] 预测 "cat", logits[1] 预测 "sat", ...
```

PI0_fast 完全类似：

```
输入:  [Action:, t₁, t₂, t₃]
目标:  [t₁, t₂, t₃, |]
logits[0] 预测 t₁, logits[1] 预测 t₂, ...
```

因为 FAST 部分的 attention mask 是因果的，每个位置只能看到之前的 token，所以 `logits[i]` 预测 `target[i+1]`。

---

## 七、推理过程

### 7.1 无 KV Cache 的朴素解码（sample_actions_fast）

```python
def sample_actions_fast(self, images, img_masks, tokens, masks, ...):
    # 1. 在语言 tokens 末尾追加 BOS token
    tokens = torch.cat([tokens, bos_token], dim=1)

    # 2. Embed 前缀 [Images, Language, BOS]（没有 FAST tokens）
    prefix_embs, ..., _ = self.embed_prefix_fast(
        images, img_masks, tokens, masks,
        fast_action_tokens=None, fast_action_masks=None
    )

    # 3. 逐步生成
    for t in range(max_decoding_steps):  # 默认 256 步
        # 每次都重新计算完整序列
        position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        att_4d = self._prepare_attention_masks_4d(prefix_att_masks, ...)

        # 完整 forward（不用 cache，每步都重算所有）
        (prefix_out, _), _ = self.paligemma_with_expert.forward(
            inputs_embeds=[prefix_embs, None],
            use_cache=False,
        )

        # 取最后一个位置的 logits → argmax/sampling → next_token
        last_logits = lm_head(prefix_out[:, -1:, :])
        next_token = torch.argmax(last_logits[:, -1], dim=-1, keepdim=True)

        # 把新 token embed 后拼到序列末尾
        next_token_emb = embed_language_tokens(next_token) * √d
        prefix_embs = torch.cat([prefix_embs, next_token_emb], dim=1)
```

**问题**：每生成一个 token 都要重新计算完整序列的 attention，计算量为 $O(T^3)$，非常低效。

### 7.2 KV Cache 优化解码（sample_actions_fast_kv_cache）

```python
def sample_actions_fast_kv_cache(self, images, img_masks, tokens, masks, ...):
    # ===== Phase 1: PREFILL =====
    # 一次性处理所有图像 + 语言 + BOS
    prefix_embs, ..., _ = self.embed_prefix_fast(
        images, img_masks, tokens_in, masks_in,
        fast_action_tokens=None, fast_action_masks=None
    )

    # Prefill 时 use_cache=True，得到 past_key_values
    (prefix_out, _), past_key_values = self.paligemma_with_expert.forward(
        inputs_embeds=[prefix_embs, None],
        use_cache=True,  # ★ 开启 KV cache
    )

    # 从 prefill 最后一个位置采样第一个动作 token
    next_token = argmax(lm_head(prefix_out[:, -1:, :]))

    # ===== Phase 2: DECODE =====
    for t in range(1, max_decoding_steps):
        # 只 embed 上一个生成的 token（1个 token，不是全部）
        next_token_emb = embed_language_tokens(next_token) * √d  # (B, 1, D)

        # Position ID = 当前总长度 - 1
        current_position_ids = (sum(current_pad_mask) - 1).long()

        # 只传入 1 个 token 的 embedding + past_key_values
        (step_out, _), past_key_values = self.paligemma_with_expert.forward(
            inputs_embeds=[next_token_emb, None],  # 只有 1 个 token！
            past_key_values=past_key_values,        # 复用之前的 KV
            use_cache=True,
        )

        next_token = argmax(lm_head(step_out[:, -1:, :]))
```

**KV Cache 原理**：

```
Prefill 阶段：
  输入: [img₁, img₂, ..., lang₁, ..., langN, BOS]  （一次性处理 ~750 个 token）
  KV cache: 存储所有 token 在每一层的 Key 和 Value

Decode 阶段（每步）：
  输入: [token_t]  （只有 1 个 token）
  该 token 的 Query 与 cache 中所有历史 Key 做 attention → 输出
  新 token 的 Key/Value 追加到 cache
```

复杂度对比：
- 无 cache：每步 $O(\text{seq\_len}^2)$，总共 $O(T \times \text{seq\_len}^2)$
- 有 cache：prefill $O(\text{prefix}^2)$ + 每步 decode $O(\text{seq\_len})$

### 7.3 温度参数

```python
temperature = self.config.temperature  # 默认 0.0

if temperature > 0:
    probs = softmax(logits / temperature, dim=-1)
    next_token = multinomial(probs, num_samples=1)  # 随机采样
else:
    next_token = argmax(logits, dim=-1)  # 贪心解码
```

- `temperature=0.0`：贪心解码（取概率最大的 token），结果确定性最强
- `temperature>0`：引入随机性，值越大越随机

---

## 八、Embedding × √d 缩放原理

### 8.1 问题来源

在 `embed_prefix_fast` 中：

```python
# 语言 token → embed_tokens → × √d_model
lang_emb = self.paligemma_with_expert.embed_language_tokens(tokens)
lang_emb = lang_emb * math.sqrt(lang_emb_dim)  # √2048 ≈ 45

# FAST 动作 token 同样处理
fast_emb = self.paligemma_with_expert.embed_language_tokens(fast_action_tokens)
fast_emb = fast_emb * math.sqrt(fast_emb_dim)
```

### 8.2 根本原因：Weight Tying

Gemma 使用**权重绑定**（weight tying）：

```python
lm_head.weight = embed_tokens.weight  # 同一个矩阵
```

这个矩阵同时用于两个地方：
- **输入端**：`embedding = W[token_id]`（取一行当 embedding）
- **输出端**：`logits = hidden_state @ W.T`（当线性层用）

### 8.3 为什么 embedding 权重很小？

作为输出层时：

```python
logits = hidden @ W.T  # d 维内积
```

如果 W 每个元素是 σ，hidden 的每个元素是 O(1)，那么：

```
logit = Σ(hidden_i × W_i)  # d 项求和

Var(logit) ≈ d × σ²
```

要让 logits 不爆炸，需要 `d × σ² ≈ 1`，即 `σ ≈ 1/√d`。

Gemma 的 `initializer_range = 0.02`，而 `1/√2048 ≈ 0.022`，非常接近。

### 8.4 问题：embedding 太小

当 W 作为 embedding 层时：

```python
embedding = W[token_id]  # 每个分量 ~ N(0, 0.02)
```

这个向量的每个分量只有 0.02 量级，非常小。而 Transformer 内部其他层（attention、MLP）的输出经过 RMSNorm 后，每个分量大约是 O(1)。

如果 embedding 是 0.02 量级，进入第一层 attention 时信号就太弱了。

### 8.5 解决：乘以 √d

```python
embedding = W[token_id] * √d

# 每个分量: 0.02 × √2048 ≈ 0.02 × 45.3 ≈ 0.9 ≈ O(1)
```

乘完之后，embedding 的每个分量变成 O(1)，和 Transformer 内部其他层的数值量级一致。

### 8.6 图像 embedding 已经缩放过

```python
def embed_image(self, image):
    image_outputs = self.paligemma.model.get_image_features(image)
    features = image_outputs.pooler_output * self.paligemma.config.text_config.hidden_size**0.5
    #                                        ↑ 这里已经乘了 √d！
```

所以 `embed_prefix_fast` 里不需要再对图像 embedding 乘 √d。

### 8.7 一句话总结

**因为 weight tying 迫使 embedding 权重很小（~1/√d），乘以 √d 是为了补偿回来，让 embedding 的数值量级和模型内部其他层匹配。**

---

## 九、关键配置参数

```python
@dataclass
class PI0FastConfig(PreTrainedConfig):
    paligemma_variant: str = "gemma_2b"           # VLM 使用 Gemma 2B
    action_expert_variant: str = "gemma_300m"      # 声明但实际未使用 Expert
    chunk_size: int = 50                           # 动作序列长度
    n_action_steps: int = 50                       # 执行的动作步数
    max_state_dim: int = 32                        # state 最大维度（零填充）
    max_action_dim: int = 32                       # action 最大维度
    max_action_tokens: int = 256                   # FAST token 最大长度
    tokenizer_max_length: int = 200                # 语言 prompt 最大 token 数
    text_tokenizer_name: str = "google/paligemma-3b-pt-224"
    action_tokenizer_name: str = "lerobot/fast-action-tokenizer"
    temperature: float = 0.0                       # 贪心解码
    max_decoding_steps: int = 256                  # 最大生成步数
    fast_skip_tokens: int = 128                    # PaliGemma 词汇表偏移量
    validate_action_token_prefix: bool = True      # 验证 "Action: " 前缀
    use_kv_cache: bool = True                      # 默认使用 KV cache
```

---

## 十、完整数据流（端到端）

### 10.1 训练流程

```
原始数据：images + state + task_text + actions
  ↓ Normalizer
归一化的 state ([-1,1]) + actions
  ↓ State 离散化
prompt = "Task: pick up cup, State: 128 64 ...;\n"
  ↓ PaliGemma Tokenizer
language_tokens = [t1, t2, ..., t200]  (padding to max_length)
  ↓ FAST Action Tokenizer (DCT + 量化 + BPE + 偏移映射)
action_tokens = [a1, a2, ..., a256]  (padding to max_action_tokens)
  ↓ embed_prefix_fast
embs = [SigLIP(images) | embed(lang_tokens)×√d | embed(action_tokens)×√d]
  ↓ Gemma 2B (single stream, causal for FAST)
hidden_states
  ↓ lm_head (取 FAST 区域)
logits → CrossEntropy(logits[:-1], action_tokens[1:]) → loss
```

### 10.2 推理流程

```
输入：images + state + task_text
  ↓ 预处理（同训练，但无 actions）
prompt = "Task: pick up cup, State: 128 64 ...;\n"
language_tokens → embed → × √d
  ↓ embed_prefix_fast (无 FAST tokens)
prefix_embs = [SigLIP(images) | embed(lang_tokens + BOS)×√d]
  ↓ Prefill: Gemma 2B → KV cache + first logit
next_token = argmax(lm_head(last_hidden))
  ↓ Decode loop × 256 步
每步: embed(next_token) → Gemma 2B(1 token + KV cache) → next logit → next_token
  ↓ 收集 256 个 action tokens
[a1, a2, ..., a256]
  ↓ detokenize_actions
PaliGemma IDs → 移除 "Action: " → 反偏移 → BPE decode → DCT 系数 → iDCT
  ↓
连续动作 (50, action_dim)  → 送给机器人执行
```

### 10.3 与 PI05 Processor 的差异

| 步骤 | PI05 | PI0_fast |
|------|------|----------|
| 维度选择 | `DimensionSelectorProcessorStep` | 无 |
| 相对动作转换 | `AbsoluteToRelativeActionProcessorStep` | 无 |
| State prompt 格式 | `"Task: ..., State: ...;\nAction: "` | `"Task: ..., State: ...;\n"` |
| 动作 Tokenizer | 无 | `ActionTokenizerProcessorStep` |
| 后处理 | `RelativeToAbsoluteActionProcessorStep` | 仅 `UnnormalizerProcessorStep` |

PI0_fast 的 processor 更简洁——不需要 delta action 转换，因为 FAST tokenizer 直接处理归一化后的动作。

---

## 十一、文件路径参考

```
src/lerobot/policies/pi0_fast/
├── modeling_pi0_fast.py       # 核心模型实现
│   ├── PI0FastPaliGemma       # VLM 封装（无 Expert）
│   ├── PI0FastPytorch         # 核心模型类
│   ├── embed_prefix_fast      # 嵌入图像+语言+FAST tokens
│   ├── _create_custom_attention_mask_fast  # FAST 专用 attention mask
│   ├── forward                # 训练前向（交叉熵损失）
│   ├── sample_actions_fast    # 朴素自回归解码
│   ├── sample_actions_fast_kv_cache  # KV Cache 优化解码
│   └── PI0FastPolicy          # Policy 包装器
│       ├── detokenize_actions # token → 连续动作
│       ├── decode_actions_with_fast  # BPE decode + iDCT
│       └── _paligemma_tokens_to_act_tokens  # PaliGemma ID → action ID
├── configuration_pi0_fast.py  # 配置类
└── processor_pi0_fast.py      # 数据预处理流水线
    ├── Pi0FastPrepareStateAndLanguageTokenizerProcessorStep  # State 离散化
    └── make_pi0_fast_pre_post_processors  # 构建 processor pipeline

src/lerobot/processor/tokenizer_processor.py
└── ActionTokenizerProcessorStep  # FAST tokenizer 封装
    ├── _tokenize_action         # DCT + 量化 + BPE 编码
    └── _act_tokens_to_paligemma_tokens  # action ID → PaliGemma ID
```

---

## 总结

### PI0_fast vs PI0/PI05 核心区别

| 方面 | PI0/PI05 | PI0_fast |
|------|----------|----------|
| **动作表示** | 连续向量 | 离散 token |
| **模型结构** | VLM + Expert 双流 | 仅 VLM 单流 |
| **训练目标** | Flow Matching + MSE | Next-token Prediction + CE |
| **推理方式** | 10步 ODE 去噪 | 自回归生成（~256步） |
| **时间步** | 需要 | 不需要 |
| **因果性** | suffix 内部双向 | FAST 内部因果 |

### 设计优势

1. **简洁性**：单流架构，无需 Expert，无需 flow matching
2. **推理优化**：复用成熟的 KV cache、贪心/采样解码技术
3. **离散化优势**：通过 DCT+BPE 压缩，减少序列长度
4. **与 NLM 对齐**：完全等同于标准语言建模，可用 NLP 技术加速

### 设计代价

1. **离散化损失**：DCT 量化 + BPE 编码有信息损失
2. **生成步数多**：需要 ~256 次自回归步骤（PI0/PI05 只需 10 步）
3. **因果约束**：FAST token 之间必须因果，限制了建模灵活性
