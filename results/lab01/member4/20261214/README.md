# Lab 01 · 组员 4：vLLM BF16 / FP8 KV 服务对照

## 结论

在同一台 `NVIDIA vGPU-32GB`、相同 `TRITON_ATTN` 注意力后端和固定 **4 GiB** KV 缓存池下，FP8 E4M3 的 KV 缓存容量从 **29,120** 增到 **58,240 Token（2.00×）**。这是日志记录的缓存容量，不是实测吞吐，也不表示整个服务的显存减半。

本次串行请求测试中，FP8 的后续生成时延（TPOT）中位数在三个输入长度下均小幅下降；首 Token 时延（TTFT）没有一致改善。每个条件只有 3 个正式样本，不据此声称显著或稳定提速。

## 实验设置与输入

- 采集日期：2026-12-14（北京时间）。GPU：`NVIDIA vGPU-32GB`；驱动：`580.76.05`。vLLM：`0.32.0`（独立环境）。
- 两组使用同一个本地 Qwen3-4B 模型目录 `/root/autodl-tmp/models/qwen3-4b`，模型权重均为 BF16。课程指定快照见[组员 3 的交接说明](https://github.com/DuLaolaoDu/KV-Cache-Quantization/blob/fbd9d3eae2d0d7fffc6fb1c0cd53f52bb0a24f24/results/lab01/member3/20261213/README.md#环境与被测版本)；本次服务实验未重新计算权重哈希。
- 固定缓存池 `4294967296` 字节、块大小 16、最大模型长度 4608；关闭前缀缓存（APC）；两组均设置 `VLLM_USE_FLASHINFER_SAMPLER=0`。唯一改变的服务参数是 `--kv-cache-dtype`：`auto`（BF16 权重下的基线）或 `fp8_e4m3`。切换配置时停止并重启服务。
- [正式输入](inputs/01-member3-layer0.json)是[组员 3 的 PR #3](https://github.com/DuLaolaoDu/KV-Cache-Quantization/pull/3)指定的[第 0 层原始结果](https://github.com/DuLaolaoDu/KV-Cache-Quantization/blob/fbd9d3eae2d0d7fffc6fb1c0cd53f52bb0a24f24/results/lab01/member3/20261213/raw/01-layer0-member3-20261213-165510/result.json)。采集器只复用其 `requests`，不使用其中的本地算子耗时。SHA256 为 `7c969c31bd085dcf14133283594e1b3abcd358810a624a4f6c6b734d9f4ff850`，与 [PR 校验清单](https://github.com/DuLaolaoDu/KV-Cache-Quantization/blob/fbd9d3eae2d0d7fffc6fb1c0cd53f52bb0a24f24/results/lab01/member3/20261213/raw-manifest.sha256)一致。
- 按 512、2048、4096 Token 三条请求逐条采集，每次生成 64 Token。每条先干跑 1 次，再测 3 次；每组 9 个正式样本，干跑和联调短测不纳入统计。

## 原始证据

| 条件       | 正式 JSON                                                  | 启动日志                                                  | 实际后端          | KV 容量（Token） |
| -------- | -------------------------------------------------------- | ----------------------------------------------------- | ------------- | ------------:|
| BF16     | [原始结果](results/01-vllm-bf16-triton-20261214-020327.json) | [完整日志](logs/01-serve-bf16-triton-20261214-020121.log) | `TRITON_ATTN` | 29,120       |
| FP8 E4M3 | [原始结果](results/01-vllm-fp8-triton-20261214-015952.json)  | [完整日志](logs/01-serve-fp8-triton-20261214-015647.log)  | `TRITON_ATTN` | 58,240       |

两份正式 JSON 均为 `schema_version=2`、`status=completed`；逐条核对了请求 ID、输入 Token ID、重复编号和实际输出长度。两份日志均记录了实际启用的注意力后端与 KV 容量，FP8 日志另明确记录了 `fp8_e4m3` 存储格式。

**FP8 Scale 来源。** 本次未进行额外校准，也未传入自定义 Scale。事后在实验实例上检查实际使用的 Qwen3-4B 快照：`config.json` 中未配置 `quantization_config`，`model.safetensors.index.json` 的 `weight_map` 未发现 K/V Scale 权重键。按照 [vLLM 0.32.0 的无校准规则](https://docs.vllm.ai/en/v0.32.0/features/quantization/quantized_kvcache/#scale-calibration-approaches)和[该版本的 Scale 加载实现](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/layers/quantization/kv_cache.py)，K/V Scale 来源为框架默认值 `1.0`。这是根据实际快照和版本实现确认的，不是启动日志直接打印的值，也未在运行时逐层读取。

早期自动选择注意力后端时，FP8 的 FlashInfer prefill 内核因 CUDA 编译器和头文件不兼容未能启动。为避免将后端变化混入主对照，两组均显式使用 `TRITON_ATTN`；此前 `FLASH_ATTN` 的 BF16 数据和联调短测均未纳入本表。

## 时延复算

TTFT 为客户端收到首个非空输出包的时间；TPOT =（末包时间 − 首包时间）÷（输出 Token 数 − 首包 Token 数），单位为 ms/Token。每条请求每组取 3 轮的中位数，变化率按 `(FP8 / BF16 − 1) × 100%` 计算，负值表示耗时减少。两组 TPOT 复算与原记录均一致。

| 输入长度（Token） | BF16 TTFT（ms） | FP8 TTFT（ms） | 变化    | BF16 TPOT（ms/Token） | FP8 TPOT（ms/Token） | 变化    |
| -----------:| -------------:| ------------:| -----:| -------------------:| ------------------:| -----:|
| 512         | 55.76         | 61.29        | +9.9% | 12.32               | 12.21              | −0.9% |
| 2048        | 193.86        | 194.85       | +0.5% | 12.60               | 12.40              | −1.6% |
| 4096        | 418.54        | 417.98       | −0.1% | 12.97               | 12.55              | −3.2% |

这是 HTTP 服务层结果，不与组员 3 的 CUDA 算子时延做绝对值比较。vLLM 由注意力后端直接消费量化 KV 缓存；本地算子测试则先显式反量化为 BF16 再调用 Attention，两者不是同一条读取路径。此次未做并发吞吐或生成质量评估。

### 在本地复算（无需 GPU）

从仓库根目录运行，输出中检查两组 TPOT 不一致样本数均为 0：

```bash
python analysis/vllm_pair_report.py results/lab01/member4/20261214/results/01-vllm-bf16-triton-20261214-020327.json results/lab01/member4/20261214/results/01-vllm-fp8-triton-20261214-015952.json
```

### 在实验机复跑（需要 GPU）

以下命令从实例仓库根目录执行。复跑前将[正式输入](inputs/01-member3-layer0.json)放在实例仓库的 `inputs/` 下，确保模型已存在并预约独占 GPU。服务启动顺序与本次主对照相同：先 `fp8-triton`，结束并停服后再 `bf16-triton`。

终端 A（先用下面的 FP8 参数；切 BF16 时改为 `label=bf16-triton`、`kv_dtype=auto`）：

```bash
source /root/autodl-tmp/member4-vllm/venv/bin/activate
mkdir -p logs
label=fp8-triton
kv_dtype=fp8_e4m3
VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve /root/autodl-tmp/models/qwen3-4b \
  --served-model-name Qwen/Qwen3-4B \
  --dtype bfloat16 --kv-cache-dtype "$kv_dtype" --attention-backend TRITON_ATTN \
  --kv-cache-memory-bytes 4294967296 --block-size 16 --max-model-len 4608 \
  --tensor-parallel-size 1 --generation-config vllm --no-enable-prefix-caching \
  --host 127.0.0.1 --port 8000 \
  2>&1 | tee "logs/01-serve-${label}-$(date +%Y%m%d-%H%M%S).log"
```

终端 B（等 `Application startup complete` 后，在课程采集器环境执行；`label` 与终端 A 当前条件一致）：

```bash
label=fp8-triton
python -m inference_labs serve --inputs inputs/01-member3-layer0.json \
  --tokens 64 --repeats 3 --apc off --label "$label" \
  --output "results/01-vllm-${label}-$(date +%Y%m%d-%H%M%S).json"
```

请组员 6 按原始时间戳独立复算至少一个请求条件，并从两份启动日志各核对一次后端和容量。
