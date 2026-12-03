# Qwen3-4B 大语言模型推理优化实验介绍

本实验工程是《Qwen3-4B 推理优化》正课的配套工程实践（版本 V1.0）。全班以 4～5 人为一组，从六道工程题中选做一题，用 3～4 周完成核心模块实现、边界测试、真 GPU 测量与对照分析，预计每组消耗 15～20 GPU 小时，实验设备为 RTX 4090 或 RTX 5090。

六道题目围绕同一套模型规格展开：目标模型固定为 `Qwen/Qwen3-4B`（36 层 Decoder、32 个 Query 头、8 个 KV 头、每头 128 维，BF16 权重约 7.49 GiB，单 Token 的 KV 缓存占 144 KiB）；其中涉及双模型草稿的 04 和 06 两题另配 `Qwen/Qwen3-0.6B` 作为草稿模型。

本文档用于帮助小组看清全盘结构并完成选题，日常安装、命令与细节分别查阅以下材料：

- 安装步骤、锁定模型快照与 `vllm serve` 共用启动配置：见 [工程入口](README.md)。
- 提案规范、JSON 结果字段、数值复算方法与故障排查：见 [通用实验手册](workflow.md)。
- AutoDL 租用实例后的首次装包与 GPU 验机流程：见 [环境配置参考](autodl-setup.md)。

---

## 一、正课内容怎样落到六道实验题

正课围绕大语言模型推理的两个主要成本展开：**历史 K/V 状态管理**与**自回归串行 Decode 步数**。六道实验题分别对应这两个环节里的关键机制，每组只需深入完成其中一题。

在 KV Cache 路径上，以 4,096 个可见位置计，Qwen3-4B 单请求仅有效 K/V 就需要 576 MiB，连续预留还会产生空间碎片，多请求重复前缀则带来大量重复 Prefill 计算。01～03 三题分别从存储压缩、分页管理与前缀复用切入：01 用真实 FP8 存储和动态缩放减少每个元素的字节占用；02 用物理页池与块表在不连续存储上维持正确注意力；03 用链式块哈希和引用计数实现多请求 K/V 共享，并把缓存拼回真实模型前向。

在推测解码路径上，单请求或小批量生成时，自回归 Decode 每产出一个 Token 都要完整读取一次模型权重，受限于显存带宽。04～06 三题分别对应验证、无额外权重的起草与预算调度：04 实现保证贪心输出和采样分布不偏离目标模型的验证器；05 实现基于已提交历史匹配的 N-gram / Suffix 候选生成器；06 实现根据已完成轮次的接受率与耗时反馈动态切换草稿长度 `K` 的策略控制器。

| 选题 | 待实现模块 | 核心机制 | 最低 GPU 与服务对照 | 更适合关注哪类问题的小组 |
|---|---|---|---|---|
| [01 KV Cache 量化](topics/01-kv-quantization.md) | `quantize`、`dequantize` | Per-tensor / per-head 动态 FP8 及反量化 | 真实 Qwen 层张量与 BF16 连续 Attention；vLLM BF16 / FP8 KV 服务对照 | 数值误差、量化尺度与存储带宽权衡 |
| [02 PagedAttention](topics/02-paged-attention.md) | `PagedKV`（`append`、`close`、`attention`） | 分页分配、尾部填充、回收与 GQA 分页注意力 | 真实 Qwen 层张量、连续 SDPA 与块大小 8 / 16 / 32 | 显存分配布局、碎片统计与状态一致性 |
| [03 Prefix Caching](topics/03-prefix-caching.md) | `PrefixCache` 与 `prefill` | 父哈希链、隔离 `salt`、LRU 淘汰与真实 K/V 续算 | Qwen3-4B 完整 Prefill 与后缀 Prefill；vLLM APC 开关对照 | 缓存索引结构、`DynamicCache` 接入与 TTFT 收益 |
| [04 推测解码验证](topics/04-verification.md) | `verify_greedy`、`verify_sample` | 多候选位置对齐、概率拒绝与正残差重采样 | 4B / 0.6B Logits、串行与批量 Verify 成本对照 | 概率分布无偏性验证与多候选采样边界 |
| [05 历史候选生成](topics/05-history-proposer.md) | `HistoryProposer` | 最长不重叠后缀匹配与增量历史更新 | Qwen3-4B 自回归与历史草稿；vLLM N-gram 或 Suffix 对照 | 字符串 / 后缀检索开销与不同文本负载特性 |
| [06 动态推测长度](topics/06-dynamic-k.md) | `AdaptivePolicy` | 按历史观测在 `{0, 1, 2, 4}` 间动态选 `K` | Qwen3-4B / 0.6B 自回归与固定 `K = 1、2、4`；EAGLE-3 为挑战 | 运行时策略决策、校准与留出集因果证据 |

---

## 二、课程提供什么，小组负责什么

为了把精力集中在算法语义与实证分析上，课程工程在 `inference_labs` 中已经搭好模型加载器（固定 `transformers==4.57.3`）、同层参考路径、预热流程、CUDA Event 与同步 Wall 计时器、原子 JSON 写入器，以及 `serve` 子命令的流式首末包计时和 Prometheus 指标采集器。

小组需要完成并交付以下四部分工作：

1. **核心模块实现**：只修改所选题对应的 `src/inference_labs/lab0*.py` 文件，补全带 `# TODO` 标记的函数或类方法，其余五道题的 TODO 保持原样。
2. **可证伪的研究假设**：结合原理写出一条明确的变化条件、观测指标、预期方向与反证条件，例如明确什么情况下新方案反而会比基线更慢。
3. **测试与边界反例**：在手算最小用例之外，编写能直接揭露常见错误实现的自选单元测试，并在真 GPU 上通过短试跑和正式矩阵校验。
4. **原始数据与可复算分析**：保留全部逐轮 JSON、vLLM 配置与启动日志，编写读入原始 JSON 过滤、统计、画图的脚本，确保组内另一位同学能够独立复算出结论中的关键数字。

编码时必须保持 `src/inference_labs/lab0*.py` 的函数签名与 [contracts.py](src/inference_labs/contracts.py) 中的 `Decision`、`Observation` 定义不变，也不得修改 [tests/student](tests/student) 下的公开测试断言来凑通过。

---

## 三、四周安排与三层验证流程

### 四周建议节奏

| 时间 | 阶段目标 | 关键产出 |
|---|---|---|
| 第 1 周 | 组队、定题、跑通手算例与环境 | 1 页纸实验 Proposal、团队分工、本地环境及模型验机记录 |
| 第 2 周 | 完成核心算法与边界测试 | 本题 `lab0*.py` 实现、全部公开测试及自选反例通过记录 |
| 第 3 周 | 完成 GPU 正式矩阵与参考服务对照 | 01～06 正式 JSON、`vllm serve` 对照数据与服务端启动日志 |
| 第 4 周 | 交叉复算、分析作图与答辩准备 | `analysis/` 画图复算脚本、6～10 页实验报告与课堂展演用例 |

### 从手算到真机的四步流程

1. **先把问题写成一页 Proposal**：参照 [通用实验手册](workflow.md) 列清假设、同层对照基线、正确性判据、GPU 测量矩阵和显存 / 指标风险预案，并分配实现、测试、测量、分析和复核分工。
2. **Level 1 · CPU 逻辑与边界验证**：默认 `python -m pytest` 只运行教师公共工具检查，并不运行各题的学生测试。实现本题模块前先运行一次本题公开测试看清输入输出与异常契约（以 03 为例，其余题替换为 `test_lab01.py`～`test_lab06.py`），实现后再加上手算例和反例边界：

```bash
python -m pytest -m student tests/student/test_lab03.py
```

3. **Level 2 · GPU 正确性与短试跑**：先用 `--smoke --repeats 1`（04～06 可加 `--tokens 8`）配全新 `--output` 路径跑通真 GPU 流程，检查输出 `status` 是否为 `completed`、是否真正经过学生路径、数值或输出序列是否对齐参考路径，并测出单格耗时来核算 15～20 GPU 小时预算。短试跑时间不作为正式性能结论。
4. **Level 3 · GPU 正式矩阵与 vLLM 对照**：确认工作量与正确性全部过关后，固定输入、随机种子、模型快照与设备状态跑正式矩阵（每条件至少重复 3 轮），每次运行独占一个新文件名；涉及服务对照的题目按共用配置独立启停 vLLM 0.32.0 采集。

---

## 四、六道选题逐题导读

### 01 · KV Cache 量化

核心接口在 [lab01_quant.py](src/inference_labs/lab01_quant.py)，由学生实现 `quantize(x, granularity, fp8_dtype)` 与 `dequantize(storage, output_dtype)`，详规见 [01 题页](topics/01-kv-quantization.md)。教师驱动每次只传入单层的 K 或 V（形状为 `[Hkv, T, D]`）；`granularity` 支持 `tensor`（返回标量 FP32 `scale`）和 `head`（返回 `[Hkv, 1, 1]` FP32 `scale`），`codes` 须保留真实 FP8 类型与同设备存储，`dequantize` 不得改写原始量化载荷。

手算建议先构造包含全零、`1e-4` 量级与几十量级的三个 Head，用同一 FP8 格式检验两种尺度粒度，分别追踪下溢变零与饱和裁剪的比例。正式 GPU 实验先在 512 / 2,048 / 4,096 Token 与第 0 / 18 / 35 层上核对 `float8_e4m3fn`、`float8_e5m2` 与 Attention 输出的相对 L2 上限，再比较 BF16 的 `attention` 与 FP8 未命中路径 `decode_then_attention`；服务侧在固定缓存池字节预算下对比 vLLM 的 `auto` 与支持的 FP8 格式（若硬件导致注意力后端改变，报告必须单列说明）。

### 02 · PagedAttention

核心接口在 [lab02_paged.py](src/inference_labs/lab02_paged.py)，实现 `PagedKV` 的 `append`、`close` 和 `attention`，详规见 [02 题页](topics/02-paged-attention.md)。教师提供两个 `[P, Hkv, B, D]` 物理块池；`append` 需先填满当前未满尾页再领新页，容量不足时返回 `False` 并保持全部页表、长度、空闲页集合与张量内容不变；`attention` 需用最后 `Q` 个 Query 按块表逻辑顺序读取全部有效 KV，正确处理 GQA 头映射（例如 `Hq = 4, Hkv = 2`）与基于绝对位置的因果遮罩，忽略尾部无效槽。

动手前建议先跑通块大小为 2、逻辑长度为 5、页表为 `[4, 1, 3]` 的手算例，并用随包轨迹脚本导出乱序分配、尾槽内容与回收状态检查（见 [02 题页](topics/02-paged-attention.md)）：

```bash
python examples/trace02.py > 02-trace.json
```

GPU 正式对照默认在 511 和 2,047 两种故意保留未满尾页的长度上比较连续 SDPA 与块大小 8 / 16 / 32 的分页路径，并结合 `replay` 在 160 槽总预算下分析 `peak_tail_waste_slots`、`allocation_failures` 与 `failed_append_calls` 的变化趋势。

### 03 · Prefix Caching

核心接口在 [lab03_prefix.py](src/inference_labs/lab03_prefix.py)，实现 `PrefixCache` 的 `block_hash`、`lookup`、`insert`、`release`、`evict` 以及模型衔接函数 `prefill`，详规见 [03 题页](topics/03-prefix-caching.md)。其中 `block_hash` 必须把前驱哈希、块内 Token 与隔离 `salt` 一起纳入身份，避免文字相同但前缀或租户不同时发生误命中；`lookup` / `insert` / `release` / `evict` 要能经受双请求并发交错查找登记、引用保护不可淘汰、满池原子失败与淘汰清空旧索引的边界测试。

进入真实前向时，`prefill` 只能用 `input_ids[:-1]` 查找并登记完整块（保留至少末位 Token 产出 Logits），并按逻辑顺序还原各层 K/V 构造请求独立的 `DynamicCache`。需特别留意 `transformers==4.57.3` 的 `DynamicCache` 按 `[1, Hkv, S, 128]` 布局（序列维在 `dim=2`），且不能让 `qwen_forward` 原地污染持久池载荷。GPU 实验在 512 / 2,048 前缀上对比完整 Prefill 与后缀 Prefill 的 `forwarded_tokens`、Logits 相对 L2 与时延，并在 vLLM 对比关闭和开启 `--enable-prefix-caching` 时的 `local_compute` Token 增量与 TTFT。

### 04 · 推测解码验证

核心接口在 [lab04_verify.py](src/inference_labs/lab04_verify.py)，实现 `verify_greedy` 和 `verify_sample`，返回 [contracts.py](src/inference_labs/contracts.py) 中的 `Decision`，详规见 [04 题页](topics/04-verification.md)。当草稿提供 `K` 个候选时，目标输出有 `K + 1` 行：前 `K` 行逐位验证对应候选，第 `K` 行只在全部接受且预算允许时用于采样 Bonus Token；`Decision.rejected_at` 采用 0-based 下标，一旦拒绝或遇到 `eos_token_id`、预算用尽立即停止，绝不使用后续行预测。

概率路径要求逐行检查权重非有限、负值、零质量行与不可达草稿支持，再用 $\min(1, p(y) / q(y))$ 决定是否接受；首次拒绝时从归一化后的正残差 $\max(p - q, 0)$ 采样纠正 Token。在占用 GPU 前，需先用自写 CPU 脚本固定三词分布各抽 3,000 次，对比“直接目标采样”“学生验证器”和“拒绝后从原目标分布错误重采样”三条分布曲线，并单独通过首位与额外位频率检测（每词偏差不超过 `0.045`）。GPU 阶段使用 4B / 0.6B 模型核对自回归、`serial_verify` 与 `batch_verify` 输出逐 Token 一致，拆解验证阶段耗时。

### 05 · 历史候选生成

核心接口在 [lab05_proposer.py](src/inference_labs/lab05_proposer.py)，实现 `HistoryProposer(min_match=2, max_match=5)`，详规见 [05 题页](topics/05-history-proposer.md)。该模块不依赖草稿神经网络，只从当前已提交历史中检索长度落在 `[min_match, max_match]` 内的最长后缀匹配，返回旧匹配位置之后至多 `limit` 个连续 Token。需确保当前后缀不能匹配自身，且旧匹配片段结束下标不超过 `len(history) - m`。

运行自然请求前，教师驱动会用 `[1, 2, 6, 7, 1, 2]` 执行控制检查以确保确实给出了预期候选，从而排除“永远返回空列表却与自回归结果一致”的假实现。正式请求须自行构造包含 `repeat`、`code`、`qa` 三类的输入文件，自然请求即使零命中也如实报告，不预设最低命中率；数据分析时按每轮 `1 + proposed` 计算目标验证位置数，按 `1 + accepted` 计算实际推进量，并在 vLLM 对照关闭推测与启用官方 `ngram` 参数时的接受长度和 TPOT。

### 06 · 动态推测长度

核心接口在 [lab06_dynamic.py](src/inference_labs/lab06_dynamic.py)，实现只接收已提交历史和过去轮次 `Observation` 列表的 `AdaptivePolicy`，输出整数 `0、1、2` 或 `4`，详规见 [06 题页](topics/06-dynamic-k.md)。策略允许维护请求内状态，但严禁偷看本轮待验证候选或目标结果；当剩余输出预算不足导致驱动裁剪有效 `K` 时（如只剩两个 Token 时 `effective_k` 被限为 1），该裁剪不算作策略主动切换。

06 题的实验数据明确拆成 `inputs/06-calibration.json`（校准阈值、选定主对比固定 `K` 及反馈对照适用的请求类别）和 `inputs/06-eval.json`（冻结策略参数后一次性运行自回归、固定 `K = 1、2、4` 与动态策略五组，不看留出集回调参数）。验收既要求留出集真实生成中存在有效轮内 `K` 切换（`switched_in_sample`），也要求通过相同轮号、相同已提交历史的分支回放给出可重放的反馈分歧证据（`feedback_contrast`）；服务对照方面需辨析本实验“单请求按轮反馈切 `K`”与 vLLM 官方按实际 `batch size` 区间切换 `K` 的观测粒度差异（EAGLE-3 作为可选挑战，不计入基础得分）。

> 六题均设有可选进阶与挑战方向（例如 01 离线校准 / 融合量化、02 异构负载 / Triton 分页读写、03 淘汰策略 / 多租户隔离、04 分布偏差扫参 / Triton 采样、05 增量后缀索引、06 成本模型或 EAGLE-3），不影响基础题取得满分；只在基础正确性与默认对照全部稳妥后再推进。

---

## 五、测量口径、vLLM 服务对照与结果判读

分析实验数据时，首先必须区分三层互相独立的测量基线，不跨层混比绝对耗时：

- **算子层（01、02）**：测量单层张量运算的 CUDA Event 与同步 Wall 耗时；`stored_bytes` 是常驻存储字节数，PyTorch `peak_allocated_bytes - allocated_before_bytes` 反映新增分配峰值（含返回张量自身占用），不能与整卡显存混为一谈。
- **独立模型前向层（03～06）**：测量 PyTorch 下的同步 Wall 时间，包含 Python 控制逻辑、数据整理与首次请求构造成本 `setup_ms`；其中 04～06 本地结果的 `ttft_ms` 是首轮生成完成时间，`tpot_ms` 扣除首轮提交的所有 Token 数。
- **HTTP 服务层（vLLM 0.32.0 对照）**：终端 A 固定 4 GiB 缓存池（`4294967296` 字节）与请求上限运行 `vllm serve`，终端 B 从学生包目录运行 `python -m inference_labs serve`；每次更换配置必须重启终端 A 服务。

服务侧指标抓取与复算遵守四条硬性约定：

1. 累计计数器（Prometheus 中通常以 `_total` 结尾）只在同一服务进程、同一测量窗口内用 `metric_delta` 做 `after − before` 差分；含预填请求的样本，预填阶段不进入差值窗口；采集结束若遇到进程重启或缺失，分别标注 `counter_reset` 与 `metric_missing`。
2. `vllm:kv_cache_usage_perc` 属于实时 Gauge，不能做前后差分，单请求串行采集结束时已释放块的回落也不能视作并发峰值占用。
3. 03 题开启 APC 时的实际服务端计算量，必须直接读取 `vllm:prompt_tokens_by_source_total{source="local_compute"}` 的窗口增量，不能用查询数减去命中数反推。
4. 流式服务 `tpot_ms` 按 `(last_packet_ms - first_packet_ms) / (len(output_ids) - first_batch_tokens)` 计算；可先用随包练习文件 [service-request-excerpt.json](examples/service-request-excerpt.json) 手算一遍 `10 ms/Token` 核对口径（该样例仅供读数练习）。

阅读任何原始 JSON 之前，先核对顶层 `schema_version`（新版为 `2`）与 `status`：只有 `completed` 表示流程正常跑完（`interrupted` 为 Ctrl-C 中断、`failed` 为执行出错、仅停留在 `running` 的快照不能当成完成）；06 题还须同时查看 `grade_status`，若为 `pending_review` 则表示已有实测切换但需交由教师复核反馈证据。少算了 Token 不自动等于请求更快；**没有看到加速，或原本的研究假设被实测数据否证，只要正确性、工作量追踪与同层归因证据充分，同样可以得到满分**。

---

## 六、五个常见失误自查

- **只跑默认 pytest 就认为核心实现已通过**：默认命令会跳过 `-m student`，必须显式按题运行对应的 `tests/student/test_lab0*.py`。
- **异常或容量不足分支留下半次写入**：无论是 02 满池追加还是 03 满池登记，失败时页表、长度、空闲池、索引与物理张量都必须维持原状。
- **混用字节口径或把预热 / 构造成本重复计入**：分清张量理论字节、PyTorch 分配峰值与 vLLM 块池占比；04～06 的 `setup_ms` 已计入 `ttft_ms` 与 `elapsed_s`，绘图汇总时不要二次叠加。
- **误读 vLLM 指标或未重启服务直接复测**：切换 APC、FP8 KV 或 N-gram 配置时必须重启 `vllm serve`；不把 Gauge 当累计量，也不用查询减命中代替 `local_compute`。
- **在 06 留出集按结果反复调阈值，或把尾轮裁剪当成策略切换**：阈值和对照规则须在 `06-calibration.json` 阶段冻结后再跑 `06-eval.json`，同时注意预算只剩几个位置时的驱动限幅不代表策略主动切换。

---

## 七、提交清单与评分标准

结题时需整理干净的代码、测试、输入与原始结果、复算分析脚本、6～10 页报告及答辩演示材料，确保**至少由组内另一位同学根据记录的命令、种子和原始 JSON 独立复算出一项关键指标**，并在报告中如实标明缺失或未验收的条件。

| 提交项 | 核心内容与核验重点 | 评分权重 |
|---|---|---:|
| 核心实现与复现说明 | 本题 `lab0*.py` 模块、完整环境信息与可复现命令；说明教师接口、本组改动与引用来源 | 30% |
| 正确性及边界证据 | 公开与自选反例测试、GPU 数值误差与逐 Token 对齐结果、容差依据与典型失败样本 | 25% |
| GPU 设计与分析 | 全部原始逐轮 JSON、vLLM 配置与启动日志、复算与作图脚本；区分工作量变化与端到端快慢 | 30% |
| 展演与现场答辩 | 演示一个可当场说清机制的小用例，以及一项可凭原始文件定位并算回的 GPU 发现 | 15% |
