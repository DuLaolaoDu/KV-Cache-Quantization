# 01 · KV Cache 量化

研究问题：在减少 KV 存储的同时，哪种 Scale 粒度能把 Attention 误差和反量化成本控制在可接受范围？例如，检验“Head 动态范围差异越大，per-head 相对 per-tensor 的误差改善越明显”。本题做真实 FP8 载荷；性能比较从独立 Attention 出发，再看 vLLM 服务侧效果。

## 1. 实现与手算

完成 [lab01_quant.py](../src/inference_labs/lab01_quant.py) 的 `quantize` 和 `dequantize`。教师驱动分别传入 K、V；每次只量化一个 `[Hkv,T,D]` 张量。原始 Query 和因果掩码不变。教师独立保留原始 K/V，各粒度接收自己的工作副本；若把全 10 的 K 原地裁到 1，其相对误差仍是 0.9。

| 契约 | 自测点 |
|---|---|
| `quantize(x, granularity, fp8_dtype)` | `codes` 的形状和设备与输入一致，dtype 是指定 FP8；`scale` 是 FP32、有限且正。per-tensor 为标量，per-head 为 `[Hkv,1,1]`。 |
| `dequantize(storage, output_dtype)` | 恢复形状，在同设备返回所需 dtype；不写回或替换 FP8 载荷。 |
| 无效输入 | 空、非有限值、不支持的格式或粒度按契约报错。为饱和、舍入、下溢以及零值制定可以解释的处理方式。 |

先造三个 Head：全零、值在 `1e-4` 量级、值在几十量级。用同一个 FP8 格式验两种粒度。手算 Scale 数量和载荷下限；再检查全零正好复原，非零 Head 中误差集中在哪个 Head。把下溢到零与显式裁剪的比例分开观察。实现时把 Scale 广播维度和 FP8 的可表示范围写进测试；不要给浮点输入直接改名字充当 FP8。

```bash
python -m pytest -m student tests/student/test_lab01.py
```

## 2. GPU 试跑与正式矩阵

```bash
python -m inference_labs 01 --smoke --repeats 1 --output results/01-smoke.json
```

先查第一层的 `bf16`、`tensor`、`head` 三条记录。后两条的 `correct` 表示三项相对 L2 是否都通过。K、V 在 E4M3 下上限为 0.10，E5M2 有效位较少，上限为 0.20。Attention 对分数变化更敏感，上限放宽到 0.50。这是课程预设的筛查标准，不是 FP8 的理论误差界。

JSON 的 `fp8_rel_l2_limits` 保存本次上限。用 `error_norms.k_rel_l2` 内的 `diff_norm / max(reference_norm, 1e-12)` 可复算 K 的误差；V 和 Attention 同理。超限或非有限的条件保留误差（非有限记为 `null`），跳过该条件计时；其他条件继续，最后报错。先查 Scale 倍率、广播方向和 K/V 哪一边偏离。报告保留数值失败的条件，但不要将其列入速度对照。

```bash
python -m inference_labs 01 --output results/01-local.json
```

默认矩阵为 512/2048/4096 Token × 层 0/18/35 × BF16/per-tensor/per-head，各至少三轮。`--queries` 不得超过本次任何条件的长度；读 `q_shape`、`k_shape`、`v_shape` 核实实际尺寸。扩展时可用相同输入 Seed 比较 `--fp8 float8_e4m3fn` 与 `--fp8 float8_e5m2`，每次用不同输出文件名。

误差核对使用同一层的原始 Q/K/V；性能测量固定张量形状、Query 和 SDPA 路径。BF16 的 `attention` 始终读原始 K/V；FP8 的 `decode` 和 `decode_then_attention` 每轮在计时外独立翻转部分码值的符号，防止复用上次反量化结果。默认数据能比较同形状的读取路径耗时；要报告同一输入的配对时延，需另让 BF16 基线读取与该轮 FP8 对应的 K/V。

| 问题 | 读哪些字段 |
|---|---|
| 占用省了多少？ | 同层同长度 `bf16.stored_bytes / FP8.stored_bytes`；FP8 分母已包含 K/V 的 Scale。 |
| 运行时多占了多少显存？ | `peak_allocated_bytes − allocated_before_bytes` 是这一轮新增的已分配显存峰值，含返回张量。例如 `decode` 返回两个新分配的 `[1,64,8]` BF16 张量，光输出就有 `2 × 1 × 64 × 8 × 2 = 2048` 字节。若差值为 2048，不能写成“另用了 2048 字节临时工作区”。 |
| 哪个量化粒度更准？ | 一并看 K、V、Attention 的相对 L2。若张量误差下降而 Attention 变化不明显，结合 Query 与 Head 分布解释。 |
| 真正的读取路径快吗？ | BF16 的 `attention` 对 FP8 的 `decode_then_attention`；`decode` 单列反量化，`encode` 对应写入。准备和复制输入、校验输出均在计时外；不要把预热算入正式样本。 |

单独的 `cached_bf16_attention` 表示复用已恢复 BF16 K/V 后的缓存命中，其常驻字节 `cached_bf16_stored_bytes` 包括 FP8 码、Scale 和 BF16 K/V。只有 `decode_then_attention` 能与 BF16 直接读取比较一次未命中的完整路径；不要把旧版 FP8 的 `attention` 当作反量化耗时。

## 3. vLLM 对照

用[共用启动配置](../README.md#vllm-参考对照)先测 `auto`，再只改 `--kv-cache-dtype` 为后端支持的格式（如 `fp8_e4m3`），重启后跑同一份请求。固定缓存池字节预算，记录各自启动日志中 KV Token 容量、后端和 Scale 来源。若后端改变，明确这不是只改存储格式的对照；服务时延与本地算子分别报告。

```bash
python -m inference_labs serve --inputs results/01-local.json --label bf16 --output results/01-vllm-bf16.json
```

```bash
python -m inference_labs serve --inputs results/01-local.json --label fp8 --output results/01-vllm-fp8.json
```

参考 [vLLM Quantized KV Cache](https://docs.vllm.ai/en/v0.32.0/features/quantization/quantized_kvcache/)。说明官方后端如何读取量化 KV，以及它与本题显式反量化的区别。官方的 per-head 校准有后端和工具要求。

## 4. 进阶、挑战与交付

- **进阶：Scale 校准。** 比较即时 Scale 与离线校准 Scale。校准和测试使用不同输入，分别报告 K/V/Attention 的误差、截断或变零比例、Scale 字节和处理耗时。交一张分层误差图，并选一个失效的层解释。
- **挑战：融合量化或混合精度。** 只选一条。保持同样的输入和误差约束，比较写入/读取阶段时延、常驻和临时字节；用一个反例说明优化成立的边界。
- **必交证据。** 测试预期与实测、三种长度的逐轮 JSON、存储和阶段耗时表、vLLM 配置和日志、至少一张误差图。报告要能区分“更省空间”“可容纳更多 Token”和“更快”。通用提交方式见[实验手册](../workflow.md)。
