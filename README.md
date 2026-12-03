# 大语言模型推理优化工程实验（V1.0）

每组 4～5 人，从下表选一题。周期 3～4 周，每组预计使用 15～20 GPU 小时，设备为 RTX 4090 或 RTX 5090。课程提供模型连接、参考路径和测量工具；小组负责题目指定的核心模块、研究假设和实验证据。每题都要在真 GPU 上执行自己的实现，再与相应参考实现对照。进阶方向可选，挑战不影响基础任务得分。

**教师发放：** 在仓库根目录运行 `make inference-student-release`，只发生成的 `dist/inference-student.zip`。源码目录含教师回归用例，不要直接复制给学生；根项目的强化学习 ZIP 不含这六题。学生解压后，从含 `pyproject.toml` 的目录开始。

选题前可先读[实验介绍](lab-intro.md)（[PDF](lab-intro.pdf)），了解正课内容与六道题的对应关系、四周安排和验收要求。

| 选题 | 自主实现 | 最低 GPU 对照 |
|---|---|---|
| [01 KV Cache 量化](topics/01-kv-quantization.md) | Per-tensor / per-head FP8 及反量化 | 真实 Qwen 层张量与 BF16 连续 Attention；vLLM 的 BF16 / FP8 KV 两组服务对照 |
| [02 PagedAttention](topics/02-paged-attention.md) | 分配、写入、回收及分页 Attention | 真实 Qwen 层张量、连续 SDPA |
| [03 Prefix Caching](topics/03-prefix-caching.md) | 块标识、共享、淘汰与真实 K/V 续算 | Qwen3-4B 完整 Prefill 与后缀 Prefill；vLLM APC |
| [04 推测解码验证](topics/04-verification.md) | 贪心验证与概率拒绝采样 | Qwen3-4B / 0.6B Logits，串行与批量 Verify |
| [05 历史候选生成](topics/05-history-proposer.md) | N-gram 或 Suffix Proposer | Qwen3-4B 自回归与历史草稿；vLLM N-gram 或 Suffix |
| [06 动态推测长度](topics/06-dynamic-k.md) | 按轮选择 K 的控制器 | Qwen3-4B / 0.6B，自回归与固定 K=1、2、4；EAGLE-3 为挑战 |

选题后先读[通用实验手册](workflow.md)，再按所选题的手算例、公开测试、GPU 试跑和正式矩阵推进。手册包含 JSON 字段、故障排查和交付目录示例。

## 安装与联调

在 AutoDL 上第一次运行，可以先按[环境配置参考](autodl-setup.md)完成安装和 GPU 验机。

使用 Python 3.11 或更高版本。先进入教师预置的 PyTorch 环境：CPU 练习可用 CPU 版，正式测量需要支持本机 GPU 的 CUDA 版。下面的安装命令安装测试和模型依赖，不会安装 PyTorch。主模型使用 [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)（36 层、32 个 Q heads、8 个 KV heads、head dimension 128，权重使用 BF16）。04、06 另用 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 作草稿。

在 24 GiB 的 RTX 4090 上，4B / 0.6B 的 BF16 权重估算约 7.5 / 1.1 GiB；目标模型 4096 Token 的 BF16 KV 载荷约 576 MiB。这些数不包括前向中间张量、CUDA 运行时或 vLLM 预留。默认本地测量为单请求；参考服务和 PyTorch 实验分开运行。这些估算不能代替真机验收。正式矩阵需留存指定机型的原始数据；没有相应设备或服务的条件标为“未验收”。

```bash
python -m pip install -e ".[dev,models]"
```

安装后在同一终端检查解释器和设备：

```bash
python -c "import platform, torch, transformers; print('Python:', platform.python_version(), 'PyTorch:', torch.__version__, 'Transformers:', transformers.__version__, 'CUDA:', torch.version.cuda, 'GPU:', torch.cuda.get_device_name() if torch.cuda.is_available() else '不可用')"
```

Transformers 应为 `4.57.3`。`GPU: 不可用` 时可以继续 CPU 练习；进入 GPU 试跑前，确认显示的是已分配的设备。若 `import torch` 失败，先切换到装有 PyTorch 的课程环境。下面两条命令分别检查入口和公共工具：

```bash
python -m inference_labs --help
```

```bash
python -m pytest
```

默认 pytest 验证教师公共工具。实现相应模块后，显式运行本题公开测试；例如：

```bash
python -m pytest -m student tests/student/test_lab03.py
```

初始项目的学生测试会因 TODO 报错。不要修改断言来使其通过。各组另写能区分正确和错误实现的边界测试。完成后用各题的 GPU 命令生成原始结果；试跑时可加 `--smoke --repeats 1`，并改用新的输出名。04–06 试跑可再加 `--tokens 8`。06 将实测切换与合法反馈对照分开判断：已经观察到切换、但对照没有结论时，结果保留为待教师复核。

镜像若未预置模型，用下面命令获取本地快照。使用已有快照时传入 `--model`、`--draft`，版本变化时同时改 `--model-revision`、`--draft-revision`。这两个版本参数用于记录，加载器使用实际提供的本地路径。

```bash
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --local-dir ./qwen3-4b
```

```bash
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir ./qwen3-0.6b
```

## vLLM 参考对照

先在 PyTorch 中验证正确性并完成同层基线。释放本地模型后，在**终端 A** 进入独立的 vLLM 环境，从能访问模型快照的目录启动参考服务，保持进程运行。课程对照锁定 vLLM 0.32.0；记录实际镜像、启动命令和注意力后端。下面是关闭前缀复用和推测的参考配置，各题只改动需要对照的选项。为 4096 Token 输入及生成留出长度余量；若调整容量或长度，在同一次对照中保持一致。

```bash
vllm serve ./qwen3-4b --served-model-name Qwen/Qwen3-4B --dtype bfloat16 --kv-cache-dtype auto --kv-cache-memory-bytes 4294967296 --block-size 16 --max-model-len 4608 --tensor-parallel-size 1 --generation-config vllm --no-enable-prefix-caching --host 127.0.0.1 --port 8000
```

**终端 B** 使用已安装学生工程的 PyTorch 环境，在学生包解压目录执行。等终端 A 的服务就绪，用随包的[请求样例](examples/prompts.json)检查流式输出和指标采集，成功时 `status` 为 `completed`。这份短例只用于联通检查。

```bash
python -m inference_labs serve --inputs examples/prompts.json --tokens 4 --smoke --repeats 1 --apc off --label connectivity --output results/vllm-smoke.json
```

正式对照用各题命令：01、03、05 分别把 `results/01-local.json`、`results/03-local.json`、`results/05-local.json` 作为 `--inputs`，采集器读取其中的 `requests`，复用实际输入 ID。02 的本地结果只有算子条件，没有 `requests`；若选做服务对照，另存一份含 `id` 和 `prompt` 的请求数组，两组共用同一文件。`prompt` 可以是文本或整数 Token 列表。

采集器串行测一个服务配置。换配置时在终端 A 停止并重启服务，终端 B 保持输入、输出预算和其余测量参数相同，另用新的 `--output`。每条请求先按完整输出预算干跑一次，保存在 `cases[].warmup`，不计入统计。对于带 `warmup` 前缀的输入，干跑与正式重复都先用 1 个输出 Token 填充前缀，再测目标请求；前缀填充不进入指标窗口。同一次重复的两次请求共用 `cache_salt`，不同重复各用新盐。

只在同一进程、同一测量窗口对累计量做 `after − before`。可用 `inference_labs.inference_lab_tools.metric_delta` 按名称和标签复算增量；缺失、重置、非有限值及分母为零均须说明原因。APC 开、关两组均看 `apc.local_compute_tokens`。采集器从配置指标读取 APC 开关；若该指标缺失，使用 `--apc on` 或 `--apc off` 声明与服务启动日志一致的开关。Gauge 不当作累计量。有预填请求时，取差值的窗口不包含预填。记录客户端 TTFT/TPOT 与服务端计数器各自的口径。不要启用 `--disable-log-stats` 或多进程 `--api-server-count`，也不要同时向同一端口发送其他请求。

参考对照必须解释官方机制，并提供同层实验或本题规定的服务对照证据。集成自主算法到 vLLM 属于进阶或挑战。单层算子时间、独立模型前向和 HTTP 服务时延分开报告；用各自基线衡量变化。不同后端的绝对差异可能来自 Kernel、布局、调度或运行环境，不能直接归因于算法。

## 测量与交付

第 1 周交 Proposal：题目、可证伪假设、主要变量和同层基线、准备实现的模块、正确性判据、GPU 计划、风险和分工。第 2 周完成实现和 CPU 边界测试；第 3 周安排 GPU 正式测量与官方对照；最后复核结果和准备展演。

先验证输出和状态，再解释性能。GPU 测量预热并同步，正式每个条件至少三轮，保存每轮值和失败样本；增加重复次数时说明理由。01–03 的 CUDA Event 与同步 wall 时间都保留，显存字段为 PyTorch 已分配值和峰值；它们和张量载荷字节数、整卡占用是不同指标。04–06 的阶段时间为同步 wall 时间，包含 Python 控制与同步成本；独立原型的时间边界不能当作 Kernel 时长。统一记录模型快照、GPU/驱动、精度、软件版本、注意力后端、输入来源、种子、长度和并发度。每次运行独占一个新的 `--output` 文件；计时外原子保存。先读 `schema_version` 和 `status`：只有 `completed` 表示正常跑完；`running` 也可能是强制终止留下的快照，`failed`、`interrupted` 保留已得到的原值。06 另看 `grade_status`。字段和兼容说明见[通用手册](workflow.md)。下载和首次加载单独记录；15～20 GPU 小时是课程配额，先用短试跑测本组的单条件耗时，再按矩阵估算正式测量时间。

| 提交项 | 内容 |
|---|---|
| 源代码与复现步骤 | 自主模块、环境和命令、输入或生成种子；指出教师接口、本组改动及引用来源 |
| 正确性证据 | 公开与自选测试、GPU 正确性检查、容差依据和有代表性的失败案例 |
| GPU 数据与图表 | 原始逐轮 JSON、服务配置与日志、图表生成脚本、计时和显存口径；标注缺失或失效条件 |
| 报告与展演 | 6～10 页，说明假设、设计、对照、结果、限制；展演准备一个小用例和一项可复算的 GPU 发现 |

评分：核心实现 30 分，正确性及边界 25 分，GPU 设计与分析 30 分，展演与答辩 15 分。没有加速或假设被否证都可以得满分，前提是有可信证据和解释。报告须说明哪些条件未验收，且能让他人凭原始文件复算关键指标。
