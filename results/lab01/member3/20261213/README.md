# 组员 3 · 01 KV Cache 量化 · 本地 GPU 实验交接

本目录交付 2026-12-13 在 `NVIDIA vGPU-32GB` 上取得的 E4M3 数据。**本地矩阵采集和离线复算完成；机型验收按用户确认已满足，同学独立复跑及 PR 复核尚待完成。**

## 先看什么

1. [任务完成情况](CHECKLIST.md)：逐项对照 TEAM、题页与 workflow，区分完成、待确认和其他成员职责。
2. [结果分析](derived/report.md)：测量口径、逐条件时延、误差和限制。
3. [误差图](derived/errors.png)、[读取路径时延图](derived/read_latency.png)：来自原始 JSON 的复算结果。
4. [逐条件对照](derived/comparisons.csv)、[阶段统计](derived/stages.csv)、[逐轮原值](derived/samples.csv)：均有源文件、case 和 repeat 定位字段。

## 测了什么，得到什么

矩阵：512/2048/4096 Token × 层 0/18/35 × BF16/per-tensor/per-head；每阶段 3 轮。共 27 条条件、81 个阶段组、243 个正式测量样本。固定 seed=42、Query 数=4、FP8=`float8_e4m3fn`。

- 18 条 FP8 条件全部通过课程 K/V/Attention 误差门限；Attention 最大相对 L2 为 0.070866（上限 0.50）。
- 含 Scale 的 KV 存储节省约 50%。这不代表整个模型显存减半。
- CUDA 中位数下，FP8 `decode_then_attention` 是对应 BF16 `attention` 的 1.518–2.435 倍；wall 为 1.427–2.269 倍。本次完整读取路径没有加速。
- per-head 在 9 个条件中 K/V/Attention 误差更低次数分别为 6/9、5/9、4/9，不声称其始终更准。
- 保留全部三轮；部分条件存在波动。比较是同形状读取路径，FP8 每轮翻转部分码值符号，并非相同数值输入的配对时延。

## 原始数据在哪里

原始 ZIP 是上传文件的逐字节副本，见 [raw-data.zip](raw-data.zip)，SHA256 为 `e2184b12eaa52b55decd9909d110bdf4658b9de32a0e01314e8d734e77d4b9ef`。`raw/` 是其逐字节展开，便于在 GitHub 上直接阅读；没有修改 JSON。

| 数据 | 路径 | 用途 |
|---|---|---|
| smoke | [64 Token、第 0 层](raw/01-smoke-member3-20261213-164546/result.json) | 正确性联调，1 轮；不进入正式统计 |
| 正式第一批 | [第 0 层](raw/01-layer0-member3-20261213-165510/result.json) | 9 个条件、三轮 |
| 正式第二批 | [第 18、35 层](raw/01-layers18-35-member3-20261213-165709/result.json) | 18 个条件、三轮 |
| 专项测试 | [测试日志](raw/01-tests-member3-20261213-164434.log) | 15 passed，包含 CUDA 设备一致性用例 |
| 文件校验清单 | [raw-manifest.sha256](raw-manifest.sha256) | 原始文件完整性核对 |

每批目录附 Git 提交号、原始日志和 GPU 快照；正式两批另有实际命令与运行用时。smoke 原始 revision 保持 `unverified-local-snapshot`；后续 SHA256 记录匹配锁定版本，未追写 smoke。

## 环境与被测版本

- 被测 Git 提交：`298c53c586476eb73c92157e342f2a565bcad3ed`；tracked diff 为空。
- 模型：Qwen3-4B；路径 `/root/autodl-tmp/models/qwen3-4b`；锁定 revision `1cfa9a7208912126459214e8b04321603b3df60c`。三份权重的所存 SHA256 记录及保存的配置已核对，未对 tokenizer 等所有文件逐个核验。
- Python 3.12.3；PyTorch 2.8.0+cu128；Transformers 4.57.3；CUDA 12.8；驱动 580.76.05；SDPA；模型 BF16。
- GPU 原始标识为 `NVIDIA vGPU-32GB`。用户于 2026-12-13 确认该实例满足课程机型验收，按此记录为满足；物理卡具体型号不另行推断，原始数据保持不变。

## 组员 6：无需 GPU 的复算

从仓库根目录执行，输出使用一个不存在的新目录：

```bash
python analysis/member3_analyze_lab01.py results/lab01/member3/20261213/raw-data.zip --output-dir results/member3-recomputed-20261213 --device-accepted
```

仅生成图表时需要 matplotlib（已有绘图库环境直接复用，不改共享 GPU 环境）。加 `--plots` 可同时生成两张图：

```bash
python analysis/member3_analyze_lab01.py results/lab01/member3/20261213/raw-data.zip --output-dir results/member3-recomputed-plots-20261213 --plots --device-accepted
```

脚本验证原始范数、形状、字节数、输入、版本、条件和重复编号，输出 CSV 与报告。误差 = `diff_norm / max(reference_norm, 1e-12)`；耗时统计为三轮中位数与 min/max；新增分配峰值为 `peak_allocated_bytes - allocated_before_bytes`，含返回张量。

## 组员 6：GPU 代表条件复跑

见 [复跑入口](../../../../analysis/member3_rerun_lab01.sh)。从仓库根目录，用明确的新输出目录执行：

```bash
bash analysis/member3_rerun_lab01.sh /root/autodl-tmp/models/qwen3-4b results/01-peer-rerun-20261213-layer35 layer35
```

当前教师 CLI 没有仅选单个长度的参数，因此 `layer35` 会测第 35 层三种长度共 9 条条件；可选 4096 Token 条件作代表。此脚本会先检查被测实现是否与记录版本一致、记录环境和 GPU 进程，再运行专项测试和指定矩阵。预约好 GPU 后执行，遇到其他计算进程则退出，不自动停止任何服务。`smoke`、`full` 模式分别用于短试跑和完整矩阵。

复跑者需补充姓名、日期、设备、命令、新 JSON 路径，核对形状、误差、存储和逐轮耗时，再记录是否复现以及差异。这里没有替同学签署复现结论。

## 组员 4：服务对照的输入

两份正式 JSON 的 `requests` 已逐项核对一致。BF16/FP8 服务两组固定选用同一份 [第 0 层原始 JSON](raw/01-layer0-member3-20261213-165510/result.json) 作为 `serve --inputs`，不用拼接原始测量数据。服务启动参数、后端、容量、日志和服务测量另由组员 4 提交。

## GitHub 交付状态

本次交付使用独立分支 `codex/member3-lab01-results` 和草稿 PR，实际上传状态以 GitHub 为准。包含 `analysis/member3_analyze_lab01.py`、`analysis/member3_rerun_lab01.sh` 及本目录，由非作者成员复核后再合并。提交不包含模型权重、虚拟环境、访问凭据或其他题的改动。
