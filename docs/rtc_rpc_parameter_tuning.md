# RTC RPC 参数配置指南（`rtc_rpc_client.py` / `rtc_rpc_server.py`）

本文面向以下两个脚本的联调：

- `examples/rtc/rtc_rpc_server.py`
- `examples/rtc/rtc_rpc_client.py`

目标是解释：

1. 这些参数如何配置。
2. 每个参数在 RTC 里的语义是什么。
3. 如何根据日志指标做闭环调参。

---

## 0. 日志术语速查表

| 日志字段 | 来源 | 含义 | 快速判断 |
| --- | --- | --- | --- |
| `Got N actions` | client `ACTION_RECV` | 本次从 server 收到的动作数（通常已裁剪过） | 越大说明本块可执行动作越多 |
| `Q=...`（`ACTION_RECV` 行） | client `ACTION_RECV` | 更新后的队列长度（RTC 模式常等于 `Got`） | 不能单独判断是否断粮 |
| `Q=...`（`MAIN` 行） | client `MAIN` | 心跳时刻队列长度（每 5s） | 频繁为 `0` 才是风险信号 |
| `executed=...` | client `MAIN` | 累计执行动作数 | 用于估算真实执行速率 |
| `real_delay=...` | server 计算、client 打印 | 本次真实延迟（步数） | 越大代表本次更“晚” |
| `actions_sent=...` | server | 本次返回给 client 的动作数 | 近似 `actions_per_chunk - real_delay` |
| `RTC latency budget ... inference_delay=...` | server | RTC 生成时使用的延迟先验（步数） | 应与 `real_delay` 量级接近 |
| `consumed_steps=...` | server RTC state | 两次有效推理间旧块被消耗了多少步 | `>= chunk_len` 代表可能出现断粮窗口 |

阅读顺序建议：

1. 先看 `MAIN` 的 `Q` 是否频繁为 `0`。  
2. 再看 `real_delay` 分布是否稳定（例如常见 `14~15`）。  
3. 最后看 server 的 `consumed_steps` 是否经常接近或超过 `chunk_len`。

---

## 1. 一套可直接使用的 20Hz 稳定配置

你当前日志显示服务端单次推理总时延常在 `~0.69s`，在 `30Hz` 下对应 `real_delay≈21`，队列余量偏小。  
若允许控制频率降到 `20Hz`，建议从下面这组参数起步。

### 1.1 Server

```bash
python examples/rtc/rtc_rpc_server.py \
  --host=0.0.0.0 \
  --port=2313 \
  --fps=20 \
  --inference_latency=0.0 \
  --obs_queue_timeout=1.0 \
  --rtc.enabled=true \
  --rtc.execution_horizon=16 \
  --rtc.prefix_attention_schedule=EXP \
  --rtc.max_guidance_weight=1.0
```

### 1.2 Client

```bash
python examples/rtc/rtc_rpc_client.py \
  --robot.type=piper_follower \
  --robot.cameras="{ front: {type: opencv, index_or_path: /dev/video8, width: 640, height: 480, fps: 30},wrist: {type: intelrealsense, serial_number_or_name: 418222063022, width: 640, height: 480, fps: 30}}" \
  --task="Pick a bottle of Nongfu Pure Water" \
  --server_address=111.2.199.31:2313 \
  --policy_type=pi05 \
  --pretrained_name_or_path=/home/lijiawei/VLA_PROJECTS/lerobotpiper/outputs/pi05_piper_filtered_static_no_interpolation_lora_vision/checkpoints/030000/pretrained_model \
  --policy_device=cuda \
  --actions_per_chunk=50 \
  --rtc_enabled=true \
  --fps=20 \
  --action_queue_size_to_get_new_actions=38 \
  --duration=120
```

> 二阶段建议（基于实测）  
> 首轮可用 `38` 启动；若日志里仍偶发 `Q=0`，第二轮优先改为 `34` 再测。

---

## 2. 参数与 RTC 语义对照

下面按“是否直接属于 RTC 算法”分类。

### 2.1 直接决定 RTC 行为的参数

| 参数 | 脚本 | RTC 含义 | 调整建议 |
| --- | --- | --- | --- |
| `--rtc.enabled` / `--rtc_enabled` | server / client | 是否启用 RTC 路径（引导新 chunk 对齐上一 chunk） | 必须两端一致，通常都设 `true` |
| `--rtc.execution_horizon` | server | 前缀对齐窗口长度（步数） | 20Hz 下建议先试 `14~18` |
| `--rtc.prefix_attention_schedule` | server | 前缀权重衰减方式（`EXP/LINEAR/ONES/ZEROS`） | 优先 `EXP`，平滑且不过硬 |
| `--rtc.max_guidance_weight` | server | 引导强度上限，越大越“硬对齐” | 先用 `1.0`，抖动明显再增 |

### 2.2 与 RTC 强相关的系统参数（决定 delay 与队列稳定性）

| 参数 | 脚本 | 对 RTC 的影响 | 调整建议 |
| --- | --- | --- | --- |
| `--fps` | client + server | 决定每步时长 `dt=1/fps`，影响 `real_delay=ceil(total_latency/dt)` | 延迟大时先降到 `20` |
| `--actions_per_chunk` | client（传给 server） | 每次产出动作长度；`real_delay` 越大，可执行动作越少 | 确保显著大于 `real_delay` |
| `--action_queue_size_to_get_new_actions` | client | 客户端何时开始“补下一块”，过小会断粮，过大也可能导致请求过于超前 | 20Hz + chunk50 建议先 `38`，若偶发 `Q=0` 再试 `34` |
| `--inference_latency` | server | 额外节流项，不是模型真实延迟 | 常设 `0.0`，避免人为加延迟 |
| `--obs_queue_timeout` | server | `GetActions` 等待观测超时 | 建议 `1.0~2.0` |

---

## 3. 关键公式（理解为什么这么配）

设：

- `dt = 1 / fps`
- `T_total` = 服务端单次总耗时（日志里的 `Total`）
- `D_real = ceil(T_total / dt)`（对应日志里的 `real_delay`）
- `N = actions_per_chunk`
- `N_send = N - D_real`（每块最终可发送动作数）

你的日志中典型值是：

- `T_total ≈ 0.69s`
- `fps=30 => dt≈0.033s`
- `D_real≈21`
- `N_send≈50-21=29`

这意味着每块只剩约 `29` 步可执行，队列容易被吃空。  
改到 `fps=20` 后：

- `dt=0.05s`
- `D_real≈ceil(0.69/0.05)=14`
- `N_send≈36`

余量明显增加，`Q=0` 的概率会下降。

---

## 4. 调参流程（建议按顺序）

1. 固定模型与相机设置，先把 `fps` 调到 `20`。  
2. 观察 2 个日志指标：
   - client: `Q` 是否频繁掉到 `0`
   - server: `real_delay` 稳态值
3. 按结果调整：
   - 如果 `Q` 偶发为 `0` 且当前阈值偏高（例如 `38`）：先减到 `34` 再看
   - 如果 `Q` 频繁为 `0` 且当前阈值已不高：再增加 `+2~+4`
   - 如果动作不够灵敏、过“黏”：`execution_horizon` 减小 `2~4`
   - 如果 chunk 交接有突变：`execution_horizon` 小幅增大，或 `max_guidance_weight` 从 `1.0` 提到 `1.5~2.0`
4. 每次只改 1-2 个参数，跑至少 `60~120s` 再判断。

---

## 5. 常见现象与对应动作

### 现象 A：`Q` 经常变成 `0`

原因：补块太晚或有效动作太少。  
处理：

- 降 `fps`（优先）。
- 增 `action_queue_size_to_get_new_actions`。
- 必要时增 `actions_per_chunk`。

### 现象 B：动作明显抖、像被“拉扯”

原因：RTC 引导过强或窗口过长。  
处理：

- 降 `max_guidance_weight`。
- 降 `execution_horizon`。
- `prefix_attention_schedule` 优先 `EXP`。

### 现象 C：交接处有跳变、不连续

原因：前缀约束不足。  
处理：

- 略增 `execution_horizon`。
- 略增 `max_guidance_weight`（小步调）。

---

## 6. 日志解读（`MAIN` / `ACTION_RECV`）

示例日志：

```text
INFO ... [ACTION_RECV] Got 35 actions | Q=35 | real_delay=15
INFO ... [MAIN] t=10s | Q=25 | executed=138
```

### 6.1 `ACTION_RECV` 是什么

`ACTION_RECV` 来自动作接收线程。该线程每次从 server 收到一块动作后，更新本地队列并打印：

- `Got N actions`：本次收到的动作数（通常已按 `real_delay` 裁剪后）。
- `Q=...`：更新后的本地队列剩余动作数。
- `real_delay=...`：服务端回传的本次真实延迟（步数）。

### 6.2 `MAIN` 是什么

`MAIN` 来自主线程监控循环（每 5 秒打印一次心跳）：

- `t=...s`：运行时长。
- `Q=...`：该时刻动作队列剩余动作数。
- `executed=...`：累计执行动作数。

### 6.3 为什么经常看到 `Got == Q`

在 `rtc_enabled=true` 时，客户端接收动作后走的是“替换队列”逻辑（`replace`），不是“追加队列”（`append`）。  
因此日志常见：

- `Got 35 actions | Q=35`

它只表示“替换后队列里有 35 条动作”，**不表示**“替换前队列已经消耗完”。

### 6.4 如何判断是否真的断粮

不要只看单条 `ACTION_RECV`。建议结合两类信号：

- `MAIN` 是否频繁出现 `Q=0`。
- server 日志是否频繁出现 `consumed_steps >= chunk_len`（整块被吃完）。

---

## 7. 经验默认值（可作为项目内模板）

- `fps=20`
- `actions_per_chunk=50`
- `action_queue_size_to_get_new_actions=38`（起始）
- `action_queue_size_to_get_new_actions=34`（若仍偶发 `Q=0`）
- `rtc.execution_horizon=16`
- `rtc.prefix_attention_schedule=EXP`
- `rtc.max_guidance_weight=1.0`
- `inference_latency=0.0`
- `obs_queue_timeout=1.0`

这组值偏向“稳定优先”，适合你当前这类远程推理 + 双相机输入场景。
