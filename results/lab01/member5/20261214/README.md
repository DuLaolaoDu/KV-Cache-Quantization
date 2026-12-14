# Lab 01 · 组员 5：Scale 校准实验

## 实验目标

比较即时 per-head Scale 与离线校准 per-head Scale 在 FP8 E4M3 KV Cache 中的误差、截断、存储和处理耗时。

## 实验条件

- 模型：Qwen3-4B
- Model revision：`1cfa9a7208912126459214e8b04321603b3df60c`
- FP8：`torch.float8_e4m3fn`
- 粒度：per-head
- 层：0、18、35
- 输入长度：512、2048、4096
- 校准 seeds：1001、1002
- 测试 seeds：2001、2002、2003
- Query：最后 4 个 Token
- GPU：NVIDIA vGPU-32GB
- Driver：580.76.05
- CUDA：12.8
- PyTorch：2.8.0+cu128
- Transformers：4.57.3

校准集与测试集使用不同 seed。每个输入长度分别计算一套 offline Scale。

## 方法

### immediate

对每个测试样本的 K/V 单独计算当前输入的 per-head Scale。

### offline

只使用校准集计算每个 Head 的最大绝对值，再固定 Scale，用于测试集量化。

### 误差

- K/V 相对 L2 门限：0.10
- Attention 相对 L2 门限：0.50
- 截断比例：量化前绝对值超过 `Scale × FP8_MAX` 的元素比例
- 变零比例：FP8 codes 等于 0 的元素比例

## 结果

正式矩阵共 54 条记录：

- immediate：27 条
- offline：27 条
- 层：3 个
- 长度：3 个
- 测试 seed：3 个
- 失败条件：0

最大误差：

| 方案 | K 最大相对 L2 | V 最大相对 L2 | Attention 最大相对 L2 |
|---|---:|---:|---:|
| immediate | 0.0267 | 0.0270 | 0.0717 |
| offline | 0.0268 | 0.0283 | 0.0831 |

offline 的最大截断比例：

- K：约 `1.91e-5`
- V：约 `3.05e-5`

所有条件均低于题目门限。

## 存储

per-head Scale 为 8 个 Head × 1 个 FP32 值：

- K Scale：32 bytes
- V Scale：32 bytes
- K FP8 codes：524,288 bytes
- V FP8 codes：524,288 bytes
- K/V 总存储：1,048,640 bytes

## 校准耗时

每个“层 × 长度”条件使用：

- warmup：1 次
- 正式重复：3 次
- 校准 seeds：1001、1002

校准流程耗时中位数：

| 层 | 512 Token | 2048 Token | 4096 Token |
|---:|---:|---:|---:|
| 0 | 0.10445 s | 0.39192 s | 0.88701 s |
| 18 | 0.10133 s | 0.39040 s | 0.88723 s |
| 35 | 0.09997 s | 0.39109 s | 0.88832 s |

该耗时包含两条校准输入的 Q/K/V 抽取和最大值统计。

## 结论

在本次校准集和测试集划分下，offline per-head Scale 没有产生验收失败。

offline 没有表现出相对 immediate 的一致 Attention 误差优势：

- Layer 0 的长序列条件中，offline 误差通常略高；
- Layer 18 的部分条件中，offline 误差低于 immediate；
- Layer 35 的结果也随输入长度变化。

因此，本实验支持“离线 Scale 可以在当前条件下保持误差门限内”，但不支持“离线 Scale 一定更准确”或“离线 Scale 一定更快”。

本次没有观察到失效层。最差 offline 条件为 Layer 0、4096 Token、test seed 2001，Attention 相对 L2 约为 0.0831，仍低于 0.50 门限。


## 跨长度泛化补充实验

为验证短长度校准 Scale 是否能用于更长输入，额外固定使用 512 Token 校准集计算 offline Scale，再测试 512、2048、4096 Token。

- 校准长度：512
- 校准 seeds：1001、1002
- 测试 seeds：2001、2002、2003
- 层：0、18、35
- 对照：immediate 与 offline_512
- 结果条数：54
- 失败条件：0

`offline_512` 的最大 Attention 相对 L2 为 `0.09164`，低于 `0.50` 门限；最大 K/V 截断比例约为 `1.80e-4 / 3.05e-5`。

因此，在本次模型、层、长度和 seed 条件下，512 Token 校准的 per-head E4M3 Scale 可以泛化到 2048 和 4096 Token 测试集。该结果不代表对其他模型、输入分布或更长上下文都成立。

详细结果：

- `scale-calibration-cross-length.json`
- `scale-calibration-cross-length-summary.csv`

## 限制

- 每种输入长度分别校准 Scale；
- 未测试用 512 Token 校准后复用到 2048/4096 Token；
- 未进行并发吞吐实验；
- 未进行生成质量评估；
- 未集成 vLLM 服务端 Scale；
- 单次编码耗时不包含 offline Scale 的一次性校准成本。

## 文件

- `scale-calibration-formal.json`：逐样本正式结果
- `scale-calibration-summary.csv`：按层、长度和方案汇总
- `scale-calibration-time.json`：校准流程耗时
- `scale-calibration-attention.png`：分层 Attention 误差图
- `validation.json`：自动校验摘要
- `commands.txt`：复现实验命令

## 解码计时说明

K 和 V 的解码现在分别调用同一个 `dequantize` 实现并独立计时。
诊断实验确认 immediate 与 offline payload 的形状、stride 和 contiguous 状态一致；在相同 payload 下，两者解码时间约为 0.168–0.174 ms。

正式矩阵中不同阶段的 CUDA Event 时间受运行顺序和 GPU 状态影响较大，因此不据此宣称 offline 解码加速。本文的主要结论使用误差、截断比例、存储字节和校准耗时；解码时间仅作为观测值保留。
