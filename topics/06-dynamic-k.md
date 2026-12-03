# 06 · 动态推测长度

研究问题：根据已经完成的轮次选择 K，能否比固定 K 更快？目标模型为 Qwen3-4B，草稿模型为 Qwen3-0.6B。基础任务是在同一条教师驱动中切换控制策略。

## 1. 先写策略约定

在 [lab06_dynamic.py](../src/inference_labs/lab06_dynamic.py) 实现 `AdaptivePolicy`。输入是当前已提交历史和过去的 [Observation](../src/inference_labs/contracts.py)；输出是整数 0、1、2、4，0 表示本轮不提草稿。可以保存请求内状态，每次生成会创建新策略实例。不能使用本轮待验证的候选或最终结果决定本轮 K。

| 场景 | 实现前要确定 |
|---|---|
| 首轮没有观测 | 选择哪个 K？理由是什么？ |
| 连续多轮只接受很少候选 | 何时降低 K？如何区分无候选和有候选但全拒？ |
| 候选多且持续接受 | 何时尝试增大 K？怎样限制震荡？ |
| 选择 K=0 | 怎样在后续轮重新获取反馈？ |
| 只剩两个可输出 Token | 选 K=4 仍可；驱动把有效 K 限为 1，为目标输出保留一位。不要把这一裁剪算成策略改变。 |

用同一 Prompt、输出预算和一串固定的目标 Token 写手算例。给左右分支各建一个新策略实例，从空观测开始，**先调用策略取得 K**。按本题回放规则，每轮 `proposed = min(K, 剩余预算 − 1)`，分支按自己的接受比例取 `accepted = round(proposed × accept_fraction)`，`committed = accepted + 1`。从目标序列依次取出这 `committed` 个 Token 追加到本分支历史，再把这轮观测交给下一轮。预算只剩一位时不再比较 K。

例如首轮实际选了 1 且预算充足，则全收分支提交前两个目标 Token，全拒分支只提交第一个。两边下一轮的历史不同，此时即使 K 不同，也不能据此判断是反馈造成的。若策略选 0，则两个分支都没有候选，只提交一个目标 Token。先按自己的规则预测各分支下一轮的 K，再写断言；只用同轮、同已提交历史的选择作反馈对照。另测冷启动、连续拒绝、没有候选或新请求重置中的至少一种，并在报告中记录预期。

```bash
python -m pytest -m student tests/student/test_lab06.py
```

## 2. 从试跑到正式矩阵

```bash
python -m inference_labs 06 --inputs examples/prompts.json --tokens 8 --smoke --repeats 1 --output results/06-smoke.json
```

应有自回归、固定 K=1/2/4、动态策略五组。先逐条核对 `output_ids`，再看动态组 `samples[].rounds`。短试跑允许没有切换。正式模式至少要有一次完整生成，在尚有草稿预算的不同轮选择两个不同的 K。跨请求、跨重复的差异，以及只在最后一个输出位置改变选择，都不计入。

另用独立对照判断**过去的反馈是否能改变 K**。两个分支从同一输入开始，各按自己选的 K、接受数和实际提交的目标 Token 推进。只有轮号与已提交 Token 序列都相同，才能比较这两个选择。默认对照分别检验“全收→全拒”、相反顺序，以及只改变过去耗时的情况。仅按初始长度或轮号改变 K，不能据此获得反馈证据。

`samples[].adaptation.switched_in_sample` 记录真实切换；`feedback_contrast` 保存可重放的 `source`、`round`、`history_ids`、两次 `selected_k` 与双方的 `observations`，没有可比差异时为 `null`。两项证据可以来自同一冻结策略的不同请求；不要声称人工对照证明了某次实测切换的原因。正式结果的 `grade_evidence.switch` 和 `.feedback` 分别指向各自的条件和重复。

用 [输入格式](../examples/prompts.json) 准备 `inputs/06-calibration.json`（校准）和 `inputs/06-eval.json`（留出）：两份各含至少两种 `kind`，使用不同的请求。用校准数据选阈值和主固定 K 基线。若要补充默认对照，也在此时确定反馈条件及适用的请求类别。`feedback_probe` 可给两组 profile 来设置对照；`feedback_traces` 则按轮列出两条等长、非空的轨迹。每个 profile 中 `accept_fraction` 在 0～1 之间，`draft_ms`、`verify_ms` 是非负毫秒数。

例如下面是一条完整的请求记录，可放入输入 JSON 数组。这个对照让两边全拒、都只提交一个目标 Token，只改变过去的草稿耗时，所以第二轮的历史可比；它不要求策略一定改变 K。若策略需要连续多轮反馈或窗口统计才调整 K，可令两分支在相同轮数内累计接受相同数量的候选、仅调整全拒轮出现的次序（例如三轮 `[1,0,0]` 对 `[0,1,0]`），使双方在目标比较轮拥有相同的已提交历史。

```json
{
  "id": "cal-code-01",
  "kind": "code",
  "prompt": "Continue the Python function: def squares(n):",
  "feedback_traces": [{
    "left":  [{"accept_fraction": 0, "draft_ms": 1, "verify_ms": 5}],
    "right": [{"accept_fraction": 0, "draft_ms": 8, "verify_ms": 5}]
  }]
}
```

两条命令各自只读取本次 `--inputs`。例如事先声明这条对照适用 `kind=code`，就在运行留出集**之前**，将上例的 `feedback_traces` 字段原样放入每条适用的留出请求；保留留出请求自己的 `id` 和 `prompt`。使用自定义 `feedback_probe` 时也这样传递。保存这两份输入、策略版本、参数和随机种子；冻结后一次跑完留出集五组，不根据留出结果更换对照或基线。事后可另列最好的固定 K，注明它是事后参考。

```bash
python -m inference_labs 06 --inputs inputs/06-calibration.json --output results/06-calibration.json
```

```bash
python -m inference_labs 06 --inputs inputs/06-eval.json --output results/06-local.json
```

核对留出结果 `requests` 中确实有声明的字段。`grade_status=passed` 表示两项证据都在；`failed` 表示正式生成没有有效切换；`pending_review` 表示真实切换成立但合法反馈对照仍无结论，由教师复核。`smoke` 只代表联调。

| 从结果回答 | 看哪些字段 |
|---|---|
| 是否真的动态 | `selected_k` 是策略选值，`effective_k` 是裁剪后上限，`proposed` 是实际候选数。画单次生成的逐轮轨迹，标出尾轮裁剪，并用 `adaptation.feedback_contrast` 核对同历史下首次因反馈而不同的选择。 |
| 接受率为何变化 | 保存提出、接受、提交数和拒绝位置。对有候选轮算平均接受长度，并另列自回归轮，比较每次目标验证实际推进了多少 Token。 |
| 省下的成本在哪里 | 对比 `draft_ms`、`verify_ms` 和 `policy_ms` 的每轮与每请求总量。每次请求新建提议器与策略的 `setup_ms` 已计入 `ttft_ms` 和 `elapsed_s`。分解用来解释变化，端到端结论仍用 `elapsed_s`、`tpot_ms` 和 `output_tok_s`。 |
| 首轮提交多个 Token 怎么算 | 本地 `ttft_ms` 是第一轮就绪时间；`tpot_ms` 排除这批提交的 Token，以之后的 Token 数为分母。一次就提交全部时 TPOT 为空。 |

## 3. vLLM 对照、进阶与交付

参考 [vLLM 动态推测解码](https://docs.vllm.ai/en/v0.32.0/features/speculative_decoding/dynamic_speculative_decoding/)。官方 `num_speculative_tokens_per_batch_size` 以 `[最小 batch,最大 batch,K]` 区间按实际批大小选 K；本题可用每轮接受反馈，观测量和决策时点不同。基础报告给一张对照表说明两条策略读到什么、何时选、选错有什么成本。若做真实区间对照，要记录实际批大小；共用采集器是串行的，无法覆盖多个批大小。如果只用固定 K 数据推算，标注为离线估计。

- **进阶：基于成本的动态策略。** 在校准集用 Draft、Verify 开销和平均提交数估计不同 K 的每提交 Token 成本。在留出集对照固定 K 和基础自适应策略；用至少一个实际请求解释估计何时失准。
- **挑战：EAGLE-3 动态 K。** 用匹配目标版本的公开权重，例如 [AngelSlim Qwen3-4B_eagle3](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3/tree/fd331e59626c8e95c392381a16ee59d518727fbb)。先保存普通 EAGLE-3 成功加载与生成的日志，确保确实有候选；再以相同请求、输出预算与并发度测至少两个固定 K。最后尝试版本支持的动态配置、局部集成或离线选择，比较候选质量、平均接受长度、验证和端到端成本。离线结果只能称为预测。
- **必交证据。** 固定和动态组的留出数据、逐轮 K 轨迹和重放用策略参数，清楚说明在哪些负载上改善、退化或差异不足。报告一条实测切换和一份合法反馈对照，另用同请求固定 K 基线解释性能。见[通用实验手册](../workflow.md)。
