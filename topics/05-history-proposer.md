# 05 · N-gram / Suffix 候选生成

研究问题：在哪类文本上，历史匹配省下的目标模型工作足以抵消查找成本？本题不用小参数草稿模型；学生模块只从历史提候选，再由 Qwen3-4B 验证。

## 1. 先手算候选，再选数据结构

在 [lab05_proposer.py](../src/inference_labs/lab05_proposer.py) 实现 `HistoryProposer(min_match=2, max_match=5)`。可以从直接查找 N-gram 开始，也可以实现 Suffix 索引。输入是**已提交**的历史，在 `[min_match, max_match]` 范围内寻找最长后缀匹配，输出从旧匹配之后取连续 Token，长度不超过 `limit`。当前后缀不能匹配自己，较早匹配片段不得与当前后缀重叠（匹配结束下标不超过 `len(history) − m`）。已有索引必须随同一请求的已提交历史更新。

| 历史与限制 | 手算结果 |
|---|---|
| `[1,2,6,7]`，匹配长度设为 2 | 末尾 `[6,7]` 无旧匹配，返回空。 |
| 在上例追加 `[1,2]`，`limit=2` | 末尾 `[1,2]` 与开头匹配，候选是 `[6,7]`。 |
| `[1,2,6,7,1,2,8,9,1,2]`，`limit=2` | 可从两个旧位置提出 `[6,7]` 或 `[8,9]`；写明选择规则，结果应可复现。 |
| `[1,2,3,4,8,2,3,9,1,2,3]`，`limit=1`，允许匹配长度 3 | 最长后缀 `[1,2,3]` 的旧位置后是 `4`；最近的二元组 `[2,3]` 后虽是 `9`，却更短，不能选它。 |
| 有匹配但 `limit=0` | 返回空；不得写入尚未提交的候选。 |

先确定匹配长度、多个匹配的取舍、候选不足时的行为，再写实现。若采用索引，明确预建、增量更新、单次查询的时间与空间成本。同一个请求在同一实例中逐步增长，观察新的匹配何时进入索引。互不相关的请求各用新实例；不要求把前一个请求的索引重置或迁移。

```bash
python -m pytest -m student tests/student/test_lab05.py
```

## 2. 从样例试跑到正式请求

```bash
python -m inference_labs 05 --inputs examples/prompts.json --tokens 8 --smoke --repeats 1 --output results/05-smoke.json
```

驱动先用 `[1,2,6,7,1,2]` 做独立的正确性检查。首轮只允许提一个候选，应得到 `[6]`；不论目标接受还是纠正，最终两个输出 Token 都应与自回归一致。检查见 `history_control`，不计入正式样本，也不回放到参考服务。

再检查自然请求：`autoregressive` 和 `history_proposer` 的 `output_ids` 应一致。区分查找后无候选（`effective_k > 0`、`proposed = 0`）与根本没有查找。控制请求通过后，即使自然请求全都没有候选，也应如实报告；不设最低命中率。始终返回空的实现应在已知命中控制请求失败。

正式请求必须包含 `kind` 为 `repeat`、`code`、`qa` 的三类，并使用唯一 `id`。参考 [输入格式](../examples/prompts.json)，另存为 `inputs/05-prompts.json`。为辨别负载类型与长度的影响，建议每类准备多个请求，并记录各条的输入 Token 数和来源。相同请求共享输出预算。

```bash
python -m inference_labs 05 --inputs inputs/05-prompts.json --output results/05-local.json
```

| 指标 | 计算与解释 |
|---|---|
| 查找是否产出候选 | 有候选的轮数 ÷ 实际查找轮数。预算不允许查找的轮次不计入分母。 |
| 候选是否正确 | `sum(accepted) / sum(proposed)`；再记每个有候选轮的平均接受数。无候选的组标记为不适用。 |
| GPU 是否少做工作 | 从每个正式样本的 `rounds` 逐轮求和：目标验证位置数为 `sum(1 + proposed)`（不含初始 Prefill），实际推进量为 `sum(1 + accepted)`，即 `sum(committed)`。例如单轮提 4 个、收 1 个，目标验了 5 个位置，历史只推进 2 个 Token。结合总轮数与 `verify_ms` 比较两条路径；轮数变少不能单独证明计算量下降。 |
| 请求是否更快 | 同一请求对比 `elapsed_s`、`tpot_ms` 及 `output_ids`；提议器和策略的每请求构造时间为 `setup_ms`，已计入 TTFT 和总耗时。`draft_ms` 是同步后得到的阶段时间，含 Python 调用和同步；若要单独比较索引操作，另做回放计时。 |

## 3. vLLM 对照

先用[共用启动配置](../README.md#vllm-参考对照)测无推测。重启后在同一配置加下面的参数测官方 N-gram。若本组选了 Suffix，也可使用固定版本支持的官方 Suffix 方案，对照时写明实际方法与依赖。

```text
--speculative-config '{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5}'
```

```bash
python -m inference_labs serve --inputs results/05-local.json --label autoregressive --output results/05-vllm-ar.json
```

```bash
python -m inference_labs serve --inputs results/05-local.json --label ngram --output results/05-vllm-ngram.json
```

服务侧用 `vllm:spec_decode_num_drafts_total`、`vllm:spec_decode_num_draft_tokens_total` 与 `vllm:spec_decode_num_accepted_tokens_total` 的差值衡量推测行为；比较服务各自的 TPOT。若变更本地输出预算，采集服务时也传入相同的 `--tokens`。阅读 [vLLM 0.32.0 N-gram](https://docs.vllm.ai/en/v0.32.0/features/speculative_decoding/n_gram/) 与所用版本代码，比较它搜索的历史范围和候选冲突处理。

## 4. 进阶、挑战与交付

- **进阶：扫描与增量索引。** 让两条路径处理相同的已提交历史，先固定候选排序，确保比较的是索引。分别报告预建、更新、查找和峰值内存；复核这个差距是否足以改变端到端耗时。
- **挑战：候选排序或动态候选长度。** 用匹配长度、历史接受率或负载特征选候选。保留固定策略，记录额外决策开销、减少的验证轮，以及留出请求的表现。
- **必交证据。** 一份历史增长与候选位置表、三类请求的本地与服务原始数据、各自基线的时延对照与一条失败或无收益案例。见[通用实验手册](../workflow.md)。
