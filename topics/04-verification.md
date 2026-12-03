# 04 · 推测解码验证

研究问题：用一轮验证处理多个候选时，怎样保持贪心输出或目标采样分布？本题的学生模块负责验证决策，教师驱动负责模型前向、候选提供和历史回滚。

## 1. 对齐预测位置，再实现贪心验证

在 [lab04_verify.py](../src/inference_labs/lab04_verify.py) 实现 `verify_greedy` 和 `verify_sample`，返回 [Decision](../src/inference_labs/contracts.py)。候选数为 K，目标有 K+1 行：第 i 行是给定已提交历史和前 i 个候选时，目标预测的下一个 Token。前 K 行用于判断候选，最后一行只用于全部接受时的额外 Token。

| 输入 | 预期 |
|---|---|
| 草稿 `[2,9,4]`，目标 `[2,3,4,5]` | 提交 `[2,3]`；接受 1 个；首拒下标 1。拒绝后不能再使用后两行预测。 |
| 草稿 `[2,3]`，目标 `[2,3,7]` | 提交 `[2,3,7]`；接受 2 个，无拒绝。 |
| 上例预算 1，或 EOS 为 2 | 提交 `[2]`；没有发生拒绝。 |
| 草稿为空，目标 `[7]`，预算允许 | 提交 `[7]`；接受 0 个，无拒绝。 |

再加首个候选即被拒、纠正 Token 为 EOS、预算已用尽（`budget=0` 返回空提交且无拒绝）和行数不符的测试。教师为 05、06 提供的贪心参考不能作为本题实现。

## 2. 验证概率路径

`p` 是目标权重（`[K+1,V]`），`q` 是草稿权重（`[K,V]`）。逐行归一化，检查大小、非有限值、负值、零质量与草稿 Token 的概率支持。候选必须按 q 生成；接受概率为 `min(1,p(y)/q(y))`。首次拒绝从正残差 `max(p−q,0)` 归一化得到的分布采样，随后结束本轮；全接受时从最后一行 p 采样。固定随机数生成器验边界，避免把概率函数偷偷变成贪心。

先用公开测试的 K=2 用例核对位置：第一个候选必接受，第二个必拒绝。输出应包含第一个候选和第二行残差给出的纠正 Token，到此停止。

**先在 CPU 上画首位分布图。** 自写一个小脚本，固定 K=1，取 `p=[[0.2,0.3,0.5],[1,0,0]]`、`q=[[0.7,0.2,0.1]]`（浮点张量）。下面三组各做 3,000 次，每组使用单独的固定种子和计数器。每次只数**首个提交 Token**。

| 图例 | 每次如何取得一个首位 Token | 理论频率（词 0、1、2） |
|---|---|---|
| 直接目标采样 | 从 `p[0]` 抽一个词。 | `[0.20, 0.30, 0.50]` |
| 学生验证器 | 从 `q[0]` 抽候选 `y`，调用自己的 `verify_sample([y], p.clone(), q.clone(), generator=rng)`，只数 `decision.tokens[0]`。 | `[0.20, 0.30, 0.50]` |
| 错误重采样 | 从 `q[0]` 抽 `y`，用同一接受规则；接受则数 `y`，拒绝则从 `p[0]` 重抽一次。仅在对照脚本中使用此规则。 | `[0.30, 0.35, 0.35]` |

错误组应偏向词 0：直接被接受的概率质量是 `min(p[0],q[0])=[0.2,0.2,0.1]`，剩余拒绝概率 `0.5` 又按 `p[0]` 分配，故与目标的理论总变差为 `0.15`。每组保存一行 `method, seed, n, count_0, count_1, count_2, tv_to_target`；核对计数之和为 `n`，用 `count_i/n` 作图，用 `0.5 × sum(abs(count_i/n − p[0,i]))` 算总变差。理论值用于核对，不代替实际频率。

**再单独验额外 Token。** 令首行 p 与 q 都为 `[1,0,0]`，候选必接受；最后一行 p 为三词均匀分布，只统计 `decision.tokens[1]`。04 驱动的 `sampling_distributions.first` 和 `.bonus` 分别检查学生验证器的首位和额外位，各用固定种子抽 3,000 次，每词频率的绝对偏差不得超过 0.045。结果保存 `seed`、`planned`、`completed`、`counts`、`target`、`tolerance`、`passed`；每次有效试验后保存，不进入生成计时。首位图的直接采样和错误重采样两组由你的脚本生成；`bonus` 不加入该图。

```bash
python -m pytest -m student tests/student/test_lab04.py
```

## 3. GPU 试跑与正式对照

```bash
python -m inference_labs 04 --inputs examples/prompts.json --tokens 8 --smoke --repeats 1 --output results/04-smoke.json
```

查看 `sampling_checks[].trials`：真实草稿模型按条件分布连续抽两个候选。`draft`、`p_candidate`、`q_candidate` 都按候选位置保存，`rejected_at` 是首拒下标或空。再查 `cases` 中自回归、`serial_verify`、`batch_verify` 的 `output_ids` 是否一致。真实 Logits 用于观察分支，保持分布仍靠上一步的统计实验。若试跑只出现一种分支，保留该记录，再换请求或种子寻找另一种。

```bash
python -m inference_labs 04 --inputs examples/prompts.json --output results/04-local.json
```

先检查每轮 `draft_ids`、`target_ids`、`committed_ids`：从开头逐位比对候选和目标，在首个不同处停止，核对 `accepted`、`rejected_at` 和实际提交；全接受才取额外预测，并遵守剩余预算。只对最终输出不够，例如目标和草稿权重相同、K=4、输出 10 个 Token 应恰好两轮。独立回放与断言在计时外执行。

正式比较串行逐位置前向和同一轮一次性前向。这里的“批量”按候选位置一起验证，仍是单请求。用 `samples[].rounds` 的 `proposed`、`accepted`、`committed` 和 `verify_ms` 核对两组工作量；串行为本轮每个位置各前向一次，一轮共 `proposed + 1` 次，批量为一次。串行预测先留在设备上，最后统一读回；`verify_ms` 仍是完整验证阶段的同步时间。每请求的构造耗时 `setup_ms` 已含在 TTFT 与总耗时中。若工作量或候选不同，再固定历史与候选重测阶段成本。若生成不一致，定位第一个分歧，核对目标行与候选的对齐、首拒后的 `target_cache_tokens`、贪心排序差，再判断数值问题。

参考 [Speculative Decoding 论文](https://arxiv.org/abs/2211.17192) 和 [vLLM 0.32.0 Rejection Sampler](https://docs.vllm.ai/en/v0.32.0/api/vllm/v1/sample/rejection_sampler/)。对照两者如何组织候选、处理拒绝后的修正和维护验证路径。不要求把验证器移植到 vLLM。

## 4. 进阶、挑战与交付

- **进阶：改变草稿质量。** 固定目标分布，构造由接近到偏离的 q，比较总变差、平均接受长度和工作量。若要把它同 GPU 延迟关联，补一组固定候选数的实际测量。
- **挑战：优化概率或接受判定。** 在相同输入和分布判据下，用 Triton 等减少中间张量或执行开销；报告统计结果以及耗时与临时字节。
- **必交证据。** 贪心状态表、正确/错误采样的频率图、真实 GPU 分支记录及串行/批量耗时表。明确标注概率证据、逐 Token 一致性与性能三个不同结论。见[通用实验手册](../workflow.md)。
