# Lab 01 组员 6 · 性能分析与独立复跑

![本地、HTTP 与校准对照](overview.png)

## 本地量化与读取

[组员 3 原始记录](../../member3/20261213/raw/) 中仅使用两个正式批次。512、2048、4096 Token × 第 0、18、35 层 × 三种格式，共 27 个条件。BF16 一个阶段，FP8 四个阶段，共 81 组、243 个样本。保留每组三轮，以中位数汇总，不剔除慢样本。smoke 仅作正确性检查。状态、条件、重复编号或误差检查失败时脚本报错，不能沿用旧表作新结果。

[读取对照](reads.csv) 中 18 个 FP8 条件均达标。相对 L2 取 diff_norm / max(reference_norm, 1e-12)，K、V 上限各 0.10，Attention 上限 0.50，实测 Attention 最大 0.070866。含 Scale 的存储节省率为 100% × (1 − FP8 stored_bytes / BF16 stored_bytes)，范围 49.99695% 至 49.99995%。[逐阶段表](local_stages.csv) 的 extra_peak_bytes 取每轮 peak_allocated_bytes 减 allocated_before_bytes 后的中位数，包含返回张量。存储字节按条件记录，不能把各阶段重复相加。

同层同长度下，FP8 decode_then_attention 与 BF16 attention 的三轮中位数之比，CUDA 为 1.518–2.435，wall 为 1.427–2.269。显式反量化后再调用 Attention 的完整路径没有加速。cached_bf16_attention 单独计时，不能代替该路径。FP8 轮间有码值符号翻转，比较的是同形状工作量。

## 第 35 层独立复跑

[逐项比较](layer35.csv) 的 change_pct = 100 × (组员 6 / 组员 3 − 1)，基数为零时留空。9 个条件、27 组、81 个正式样本。9 项存储字节和 18 项 FP8 误差与原始记录逐值一致。复跑 CUDA 读取比为 1.673–2.147，wall 为 1.576–1.948，方向一致。512 Token 的 per-head CUDA 读取比由 2.435 降至 1.891，三轮不足以证明稳定变化。

![第 35 层存储和读取时间](storage.png)

**复核示例**　打开 [原始复跑包](../../../../member6-reproduction-20261214.tar.gz) 中的正式 result.json，定位 512-layer-35-tensor，与同长度 bf16 对比。存储节省率为 (1 − 1048584 / 2097152) × 100% ≈ 49.99962%。同一 BF16 条件的 attention 三轮 CUDA 中位数从 0.230976 ms 变为 0.248512 ms，变化约 +7.59%。两列显存分别取各自中位数，新增峰值按逐轮差值取中位数。

## vLLM 服务

[HTTP 表](http.csv) 使用[组员 4 的请求和日志](../../member4/20261214/)。TRITON_ATTN、固定 4 GiB KV 池，日志容量从 29,120 增至 58,240 Token。对照同一输入、每次输出 64 Token，逐请求取首包时间为 TTFT，TPOT = (末包 ms − 首包 ms) / (输出 Token 数 − 首包 Token 数)。各取三轮中位数，再按 100% × (FP8 / BF16 − 1) 计算变化。

按输入长度升序，TTFT 变化为 +9.92%、+0.51%、−0.13%，TPOT 为 −0.92%、−1.62%、−3.24%。服务后端直接消费量化缓存，客户端计时还包含服务开销。串行样本无法推断并发吞吐或显著性。此处仅复算已有请求，未重启服务。

## Scale 校准

[校准对照](scales.csv) 使用组员 5 的 formal 和 cross-length 两份 JSON。校准种子 1001、1002，测试种子 2001–2003。每个长度、层、方案取三个测试种子的中位数，CUDA 时间先在种子内取三轮中位数。clip_fraction 和 zero_fraction 分别表示截断和变零比例，K、V Scale 各 32 Bytes。两份实验的即时基线分开保留，图中即时值取 formal。

第 35 层、4096 Token，同长度离线校准与固定 512 校准的 Attention 误差分别为 0.04632 和 0.06234，K 截断比例分别约 0.0000715% 和 0.01519%。该例提示短输入校准可能损失精度。[校准耗时](calibration_time.csv) 由 time JSON 的 seconds 三轮取中位数，512 Token 约 0.100–0.104 s，4096 Token 约 0.887–0.888 s。一次性校准与逐次读取分开统计。未独立复跑校准实验。

**解码计时限制**　组员 5 提交 d9297fa 的 scale_calibration_formal.py 第 144–145 行先执行完整的 K/V 解码再选取返回值。两项计时均包含 K 和 V，不能分别归因或相加。汇总表排除 decode_k_cuda_ms 和 decode_v_cuda_ms，保留 decode_then_attention_cuda_ms。快照中的原始记录未改动。

## 复算与溯源

在仓库根目录运行 `python analysis/member6_compare.py`，本地验证使用 Python 3.13.9，先运行 `python -m pip install matplotlib==3.10.6`。无需 GPU、模型或 Git 历史。缺少支持的中文字体时自动使用英文图例。组员 5 数据由 [随附快照](member5-d9297fa.zip) 读取，逐字节取自 Git 对象 d9297fa3caf4ca5df5ed776a660d7da3dae92857 的 results/lab01/member5/20261214/scale-calibration-{formal,cross-length,time}.json。请保留组员 3、4 的原始目录和日志。根目录保留 member6-reproduction-20261214.tar.gz，SHA256 为 dd8557bfac887fb0bec9b90c6b56d591f816cf0d4bbfc765f28e3590ef68a46c。脚本重写本目录的派生表和图。

原始包内 member6/smoke-20261214-165614 和 member6/layer35-20261214-165951 各有 result.json、command.txt、tests.log、nvidia-smi.txt、模型校验及运行日志。组员 3 被测版本 298c53c586476eb73c92157e342f2a565bcad3ed，复跑工作树 fbd9d3eae2d0d7fffc6fb1c0cd53f52bb0a24f24，脚本核对核心文件。Qwen3-4B revision 1cfa9a7208912126459214e8b04321603b3df60c，Python 3.12.3，PyTorch 2.8.0+cu128，CUDA 12.8，Transformers 4.57.3，NVIDIA vGPU-32GB，驱动 580.76.05。seed 42，4 Queries，float8_e4m3fn。

如需再次测量，使用上述复跑工作树和空闲 GPU，先核对 smoke，再单独执行正式命令，每次使用新输出目录。

~~~bash
bash analysis/member3_rerun_lab01.sh /root/autodl-tmp/models/qwen3-4b "/root/autodl-tmp/member6/smoke-$(date +%Y%m%d-%H%M%S)" smoke
bash analysis/member3_rerun_lab01.sh /root/autodl-tmp/models/qwen3-4b "/root/autodl-tmp/member6/layer35-$(date +%Y%m%d-%H%M%S)" layer35
~~~
