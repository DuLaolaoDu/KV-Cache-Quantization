# 组员 3：本地 GPU 实验数据复核与交接

## 已验证的范围

本次为 01 题 E4M3 本地算子实验。27 个正式条件齐全：512/2048/4096 Token × 层 0/18/35 × BF16/tensor/head；每阶段 3 个正式样本，共 81 个阶段组、243 个测量样本。64 Token smoke 不纳入统计。
18 个 FP8 条件的 K、V、Attention 相对 L2 均从原始范数复算并通过课程门限（0.10、0.10、0.50）；张量形状、存储字节、重复编号、模型参数、输入 ID 和两批环境均已核对。上传日志记录 15 passed（含 CUDA 设备一致性用例）。

## 主要结果

| 方案 | 存储节省范围 | 最大 K 误差 | 最大 V 误差 | 最大 Attention 误差 | CUDA 读取路径慢于基线的倍数范围 | wall 倍数范围 |
|---|---:|---:|---:|---:|---:|---:|
| tensor | 49.999619%–49.999952% | 0.027054 | 0.027083 | 0.070866 | 1.518–2.409× | 1.427–2.269× |
| head | 49.996948%–49.999619% | 0.026926 | 0.026921 | 0.066365 | 1.535–2.435× | 1.446–2.256× |

18 个 FP8 条件的 CUDA 和 wall 读取路径中位数均高于同层同长度 BF16。此次数据支持“KV 存储约减半、数值误差达标”，没有观察到读取路径加速。显式反量化增加了恢复 BF16 张量的工作；本次测量能定位各阶段开销，不能将全部时延差异只归因于某一个机制。

## 逐条件读取路径（CUDA Event，中位数，ms）

| 层 | Token | 方案 | BF16 attention | FP8 decode_then_attention | FP8/BF16 耗时倍数 |
|---:|---:|---|---:|---:|---:|
| 0 | 512 | head | 0.261984 | 0.482560 | 1.842 |
| 0 | 512 | tensor | 0.261984 | 0.552960 | 2.111 |
| 0 | 2048 | head | 0.306912 | 0.689152 | 2.245 |
| 0 | 2048 | tensor | 0.306912 | 0.593920 | 1.935 |
| 0 | 4096 | head | 0.456000 | 0.797472 | 1.749 |
| 0 | 4096 | tensor | 0.456000 | 0.803424 | 1.762 |
| 18 | 512 | head | 0.233600 | 0.560128 | 2.398 |
| 18 | 512 | tensor | 0.233600 | 0.492320 | 2.108 |
| 18 | 2048 | head | 0.304000 | 0.701440 | 2.307 |
| 18 | 2048 | tensor | 0.304000 | 0.732192 | 2.409 |
| 18 | 4096 | head | 0.430592 | 0.683648 | 1.588 |
| 18 | 4096 | tensor | 0.430592 | 0.714752 | 1.660 |
| 35 | 512 | head | 0.230976 | 0.562368 | 2.435 |
| 35 | 512 | tensor | 0.230976 | 0.541696 | 2.345 |
| 35 | 2048 | head | 0.355616 | 0.545792 | 1.535 |
| 35 | 2048 | tensor | 0.355616 | 0.539648 | 1.518 |
| 35 | 4096 | head | 0.436192 | 0.769024 | 1.763 |
| 35 | 4096 | tensor | 0.436192 | 0.723712 | 1.659 |

## 重复间波动

CUDA 重复间最大 max/min 出现在 `512-layer-0-bf16` 的 `attention`：min/median/max = 0.245536/0.261984/0.685312 ms，max/min = 2.791。所有样本均保留，未将首轮删除。每阶段只有三轮，本次报告描述性中位数和范围，不据此声称统计显著性；代表条件的独立复跑还需核对稳定性。

## Scale 粒度

per-head 比 per-tensor 多 56 字节：K/V 各有 8 个 FP32 Scale 共 64 字节，per-tensor 共 8 字节。
在 9 个同层同长度条件中，per-head 的 K/V/Attention 误差更低次数分别为 6/9、5/9、4/9。不能据此声称 per-head 在所有条件或所有指标上更准，也没有改变 Head 动态范围来验证因果假设。

## 口径与公式

- K/V/Attention 相对 L2 = diff_norm / max(reference_norm, 1e-12)。
- 存储节省 = 1 − FP8.stored_bytes / BF16.stored_bytes；存储倍数为上述字节比值的倒数。均含 K/V Scale；不含模型权重与其他运行时分配。
- 阶段耗时使用同条件 3 轮的中位数，同时保留最小、最大值和全部原值；未剔除异常样本。
- speedup = median(BF16 attention) / median(FP8 decode_then_attention)。大于 1 才表示本口径下更快；slowdown 是其倒数。CUDA 与 wall 分别计算，不混用。
- 新增分配峰值 = peak_allocated_bytes − allocated_before_bytes；含返回张量，不能写成纯临时工作区，也不能当作整卡显存占用。
- cached_bf16_attention 代表已经恢复 BF16 KV 后的缓存命中；常驻存储还包含 BF16 KV，不能用它替代完整反量化读取路径声称加速。
- 同层同长度比较固定 Q 和张量形状；FP8 计时每轮翻转部分码值符号，BF16 读原始 KV，因此是同形状路径比较，不是相同数值输入的配对计时。
- 两批命令总运行用时约 14+17=31 秒（含模型加载和记录，且为秒级估时），不能当作某个算子耗时或全组 GPU 使用总量。

## 环境与来源

- GPU：NVIDIA vGPU-32GB；驱动 580.76.05；CUDA 12.8。用户于 2026-12-13 确认该实例满足课程机型验收；按此确认记录为满足。原始设备标识仍保留 vGPU-32GB，不推断为具体物理卡型号。
- Python 3.12.3；PyTorch 2.8.0+cu128；Transformers 4.57.3；后端 sdpa；模型权重 torch.bfloat16。
- Git：`298c53c586476eb73c92157e342f2a565bcad3ed`；所存 tracked diff 为空。
- 模型对应课程锁定 revision `1cfa9a7208912126459214e8b04321603b3df60c` 的三份权重：本次依据上传的 SHA256 计算记录核对，三者均匹配官方值；保存的 config.json 内容也匹配。分析端没有重新读取约 8 GB 的实际权重文件，tokenizer 等其他文件没有逐个校验。
- smoke 原始 JSON 保持 `unverified-local-snapshot`，没有追写或修改原始数据；后续正式 JSON 已记录锁定 revision。

官方校验值来源：
- [model-00001-of-00003.safetensors](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/model-00001-of-00003.safetensors)
- [model-00002-of-00003.safetensors](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/model-00002-of-00003.safetensors)
- [model-00003-of-00003.safetensors](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/model-00003-of-00003.safetensors)
- [config.json](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json)

## 可复算产物与交接

- `../raw-data.zip`：上传包的逐字节副本，内部原始 JSON 不变；SHA256 见 validation.json。
- `samples.csv`：243 行逐轮值，含源 JSON、case 下标、stage、repeat，可定位回原始测量。
- `stages.csv`：81 个阶段的 CUDA/wall 中位数、范围和新增分配峰值；encode/decode/cached_bf16_attention/decode_then_attention 分开。
- `comparisons.csv`：18 个 FP8 条件相对 BF16 的存储、误差和读取路径对照。
- `errors.png`、`read_latency.png`（使用 --plots 时）：误差图、CUDA/wall 读取时延图，误差棒是三轮最小–最大值，不是置信区间。数据源为本包两份正式 JSON；详细路径和点的来源由 CSV 给出。
- 复算命令：`python analysis/member3_analyze_lab01.py results/lab01/member3/20261213/raw-data.zip --output-dir results/member3-new-review --plots --device-accepted`（从仓库根目录执行）。仅画图需要 matplotlib；不加 --plots 时只需 Python 标准库。输出目录必须是新目录。
- 组员 6 需独立复算并复跑一项代表条件后，再由小组声称已交叉复现。本次是对所交数据的离线复算，没有重新执行 GPU 测量。
- 组员 4 可选择任一份正式 result.json 的 requests 做 BF16/FP8 服务对照，两组使用相同文件；两批 requests 相同。无需改写或拼接原始 JSON。

## 尚未完成或未验收

vLLM BF16/FP8 服务对照及启动日志未包含在本包；另一位组员的代表条件复跑尚无记录。E5M2 扩展、Scale 校准和融合/混合精度未开展，不作为已完成内容。单一 seed、4 个 Query、每阶段三轮的结果不能直接外推到端到端吞吐、其他负载或官方融合后端。

## 图表

![误差](errors.png)

![读取路径时延](read_latency.png)
