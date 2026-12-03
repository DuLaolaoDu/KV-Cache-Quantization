# 03 · Prefix Caching

研究问题：多长的公共前缀才能抵消缓存查找和 K/V 拼接开销？先证明哪些 Token 可以复用，再比较本地 Prefill 和 vLLM 的请求首 Token 时延（TTFT）。

## 1. 验证缓存身份、共享和回收

在 [lab03_prefix.py](../src/inference_labs/lab03_prefix.py) 实现 `block_hash`、`lookup`、`insert`、`release`、`evict`。先用字符串或小张量作载荷，把缓存管理同模型前向分开调试。

设块大小为 2，先用 `[11,12,21,22,7]` 填入前两个完整块，再查下表。为测试引用计数，让两个请求都持有同一个物理块，观察第一个请求结束后该块仍不可淘汰。

| 查找序列 | 预期命中 | 要排除的错误 |
|---|---:|---|
| `[11,12,21,22,8]`，同隔离域 | 4 Token | 公共前缀被当成整请求匹配 |
| `[11,12,21,99,8]`，同隔离域 | 2 Token | 未填满或不相同的块被标成命中 |
| `[90,91,21,22,8]`，同隔离域 | 0 Token | 只看第二块的 Token，不看前驱 |
| `[11,12,21,22,8]`，不同 salt | 0 Token | 跨隔离域复用 |

记录“请求 → 物理块”“身份 → 物理块”与每块引用数。部分命中只持有连续前缀；如果 `lookup` 后已有其他请求登记同一身份的块，`insert` 应持有该块，而不是再分配。交错测试先让 A、B 查到同一缺块再登记：只占一个物理块，关闭 A 后 B 仍持有引用。再从容量一的空池登记两个块，失败前后的池、索引和引用数必须完全相同。还要证明淘汰后即使复用同一物理 ID，旧身份也查不到。

```bash
python -m pytest -m student tests/student/test_lab03.py -k "not prefill"
```

## 2. 把缓存接入真实 Qwen 前向

完成 `prefill`。用 `input_ids[:-1]` 查可复用块，保证至少有一个 Token 在本次前向中产出 Logits。为命中请求按逻辑顺序恢复各层 K/V，构造请求自己的 DynamicCache（Transformers 4.57.3 使用 `layers` / `update`，已移除旧版 `key_cache` 与 `from_legacy_cache`），再把未命中的后缀交给教师 `qwen_forward`。参考 [Transformers Cache API](https://huggingface.co/docs/transformers/v4.57.3/en/cache_explanation)。

调试时打印三项长度：原始 Prompt、恢复前缀、实际送入模型的后缀。后两者之和应等于第一项。注意 `qwen_forward` 会更新 cache；持久池载荷不应被这次更新改写，也不应保留整条序列的存储视图。只登记 `input_ids[:-1]` 中未命中的完整块，透传 `logits_to_keep`，异常也要释放请求引用。比较完整重算与后缀前向在相同位置的 Logits。

先在 CPU 上运行本题全部公开测试。新增的 `test_prefill_cpu_work_and_suffix_logits` 使用课程锁定的 Transformers 4.57.3，在本机随机初始化一个两层 Qwen3；无需 CUDA、模型快照或网络。它先登记 32 个前缀 Token，再换一个含 3 个 Token 的后缀测热请求；冷请求改变前缀首 Token。测试既监听模型实际前向的 Token 数（热 3、冷 35），也把两条请求最后三个位置的 Logits 分别与各自的完整重算对齐。若工作量不符，先查是否误命中或整段重算；工作量对上但 Logits 不符，再查 K/V 层顺序和位置。

```bash
python -m pytest -m student tests/student/test_lab03.py
```

上述测试通过后，用真实权重做 GPU 试跑：

```bash
python -m inference_labs 03 --smoke --repeats 1 --output results/03-smoke.json
```

32 Token 试跑中，热组应复用 32 个 Token，只前向 3 个；冷组应复用 0 个，前向 35 个。若第二次冷请求开始命中，先检查身份或隔离域；若计数正确而 Logits 错，依次查层顺序、张量拼接轴、缓存长度和后缀位置。

## 3. 正式测量与 APC 对照

```bash
python -m inference_labs 03 --output results/03-local.json
```

默认是前缀 512/2048 × `shared` / `first_token_differs`，后缀均为 3 Token。热组只固定整块前缀，每个正式重复换请求 ID 和未出现过的等长后缀；冷组还使用新 salt。按每项的 `request_id` 与 `suffix` 对齐完整前向和缓存前向，验证与计时使用各自的缓存。直接重放上次完整输出不能算前缀加速。

- **工作量：** 驱动在计时外监听模型前向，读取起始缓存长度 `reused_tokens`、实际输入总长度 `forwarded_tokens`。两者之和必须等于 `prompt_tokens`，且实测复用量必须与 `prefill` 返回值一致。冷组分别核实同域首 Token 不同和计时所用新隔离域两种情况。`hit_ratio_per_input` 的分母是整个 Prompt。
- **时间：** 对照 `full_prefill` 与 `cached_prefill`，再对照 `full_first_token` 与 `cached_first_token`。后二者多一步 argmax，反映本地模型内首 Token 就绪时间；网络、排队和序列化不在内。默认热组计时不含先前请求的填充。
- **正确性：** 记录 `logits_rel_l2`、首 Token 一致性（`first_token_match`）及一条缓存状态轨迹。应在同一请求下比较，不能用两条不同冷/热 Prompt 的 Logits 互比。

用[共用启动配置](../README.md#vllm-参考对照)先关闭 APC，采集后再将 `--no-enable-prefix-caching` 换为 `--enable-prefix-caching`，重启、复测同一份请求。服务脚本会在每轮先发该行的 `warmup`，再对目标请求做差分。用 1 个输出 Token 即可测服务 TTFT。

```bash
python -m inference_labs serve --inputs results/03-local.json --tokens 1 --apc off --label apc-off --output results/03-apc-off.json
```

```bash
python -m inference_labs serve --inputs results/03-local.json --tokens 1 --apc on --label apc-on --output results/03-apc-on.json
```

只在 APC 开启且查询增量大于零时计算 `apc.hit_rate.value = Δhits / Δqueries`；APC 关闭记不适用。两组的实际计算量都看 `apc.local_compute_tokens.value`，即 `vllm:prompt_tokens_by_source_total{source="local_compute"}` 的增量。实际零值是 `0`，指标缺失为 `null`/`metric_missing`，可检测到的重启或计数器回退为 `null`/`counter_reset`。不要用查询减命中推算计算量。若计数无变化，先读服务日志、确认块大小和盐隔离，再查 [vLLM APC 设计](https://docs.vllm.ai/en/v0.32.0/design/prefix_caching/)。

## 4. 进阶、挑战与交付

- **进阶：淘汰策略。** 相同块预算、同一条请求轨迹，对比 LRU 和另一规则。轨迹应包含热点转移；交命中率、重算 Token、淘汰频次和管理成本。
- **挑战：多租户隔离或预热。** 比较策略前后同租户与跨租户请求的命中/TTFT；记录预热成本及不复用时的额外工作。跨租户命中应由可重放测试排除。
- **必交证据。** 一条可解释的共享与淘汰轨迹、两个前缀长度的冷/热 Logits 与时延、APC 开关原始数据及日志。至少复算一条命中率，并解释命中带来的工作量变化是否反映到 TTFT。见[通用实验手册](../workflow.md)。
