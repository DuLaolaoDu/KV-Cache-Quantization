"""教师提供的推理实验测量工具。"""


def scrape_metrics(base_url="http://127.0.0.1:8000"):
    """保留原指标与标签；JSON 无法表示的浮点值单独注明。"""
    from math import isfinite
    from urllib.request import urlopen

    from prometheus_client.parser import text_string_to_metric_families

    with urlopen(base_url + "/metrics", timeout=10) as response:
        body = response.read().decode()
    rows = []
    for family in text_string_to_metric_families(body):
        for sample in family.samples:
            row = {"name": sample.name, "labels": dict(sample.labels), "value": sample.value}
            if not isfinite(sample.value):
                row.update(value=None, reason="non_finite")
            rows.append(row)
    return rows


def metric_delta(before, after, name, *, with_reason=False, **labels):
    """测量窗口中累计量的增量；可选择取回不可用的原因。"""
    from math import isfinite

    def select(snapshot, metric, filters):
        return {
            tuple(sorted(s["labels"].items())): s["value"] for s in snapshot
            if s["name"] == metric and all(s["labels"].get(k) == str(v) for k, v in filters.items())
        }

    a, b = select(before, name, labels), select(after, name, labels)
    old_start = select(before, 'process_start_time_seconds', {})
    new_start = select(after, 'process_start_time_seconds', {})
    reason = value = None
    if old_start and new_start and old_start != new_start:
        reason = 'counter_reset'
    elif not a or not b:
        reason = 'metric_missing'
    elif a.keys() != b.keys():
        reason = 'labels_changed'
    elif any(x is None or not isfinite(x) for x in (*a.values(), *b.values())):
        reason = 'non_finite'
    elif any(b[k] < a[k] for k in a):
        reason = 'counter_reset'
    else:
        value = sum(b[k] - a[k] for k in a)
        if not isfinite(value):
            value, reason = None, 'non_finite'
    if with_reason:
        return {"value": value, "reason": reason}
    if reason:
        raise ValueError(f"{name} {labels}: {reason}")
    return value


def apc_metrics(before, after, declared=None):
    """Both APC configurations use the engine's actual local-compute counter."""
    config = {s['labels']['enable_prefix_caching'].lower() for snap in (before, after) for s in snap
              if s['name'] == 'vllm:cache_config_info' and 'enable_prefix_caching' in s['labels']}
    declared_value = {'on': True, 'off': False, None: None}[declared]
    if config and config not in ({'true'}, {'false'}):
        raise ValueError(f'serve: inconsistent cache_config_info.enable_prefix_caching: {sorted(config)}')
    enabled = config == {'true'} if config else declared_value
    if declared_value is not None and enabled != declared_value:
        raise ValueError('serve: --apc conflicts with cache_config_info.enable_prefix_caching')
    hits = metric_delta(before, after, 'vllm:prefix_cache_hits_total', with_reason=True)
    queries = metric_delta(before, after, 'vllm:prefix_cache_queries_total', with_reason=True)
    rate = reason = None
    if enabled is None:
        reason = 'apc_unknown'
    elif not enabled:
        reason = 'apc_disabled'
    elif hits['reason'] or queries['reason']:
        reason = hits['reason'] or queries['reason']
    elif queries['value'] == 0:
        reason = 'no_queries'
    elif hits['value'] > queries['value']:
        reason = 'hits_exceed_queries'
    else:
        rate = hits['value'] / queries['value']
    return {
        'enabled': enabled, 'hits': hits, 'queries': queries, 'hit_rate': {'value': rate, 'reason': reason},
        'local_compute_tokens': metric_delta(before, after, 'vllm:prompt_tokens_by_source_total',
                                             source='local_compute', with_reason=True),
    }


def stream_completion(prompt, output_tokens, *, model="Qwen/Qwen3-4B",
                      base_url="http://127.0.0.1:8000", cache_salt=None, partial=None):
    """发送一条固定输出长度的请求。partial 在流中断时仍保留已收到的数据。"""
    import json
    from time import perf_counter
    from urllib.request import Request, urlopen

    def valid_ids(ids):
        return isinstance(ids, list) and all(type(t) is int and t >= 0 for t in ids)

    if not (isinstance(prompt, str) or valid_ids(prompt)) or not prompt:
        raise ValueError('serve.prompt: expected nonempty text or a list of integer token IDs')
    payload = {
        "model": model, "prompt": prompt, "max_tokens": output_tokens,
        "temperature": 0, "ignore_eos": True, "add_special_tokens": False,
        "stream": True, "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }
    if cache_salt is not None:
        payload["cache_salt"] = cache_salt
    req = Request(base_url + "/v1/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    out = {} if partial is None else partial
    tokens = []
    out.update(output_ids=tokens, first_batch_tokens=0, first_packet_ms=None, last_packet_ms=None,
               ttft_ms=None, tpot_ms=None)
    usage = None
    done = False
    start = perf_counter()
    try:
        with urlopen(req, timeout=120) as response:
            for line in response:
                packet_ms = 1000 * (perf_counter() - start)
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(event["error"])
                if event.get("usage") is not None:
                    usage = event["usage"]
                choices = event['choices']
                if not choices:
                    continue  # separate usage trailer
                if len(choices) != 1:
                    raise ValueError('serve.choices: expected one completion')
                choice = choices[0]
                if 'prompt_token_ids' not in out:
                    ids = choice.get('prompt_token_ids')
                    if not valid_ids(ids) or not ids:
                        raise ValueError('serve.prompt_token_ids: missing or invalid first packet IDs')
                    out['prompt_token_ids'] = ids
                    if isinstance(prompt, list) and prompt != ids:
                        raise ValueError('serve.prompt_token_ids: IDs differ from submitted prompt')
                ids = choice.get('token_ids')
                if ids is None:
                    continue
                if not valid_ids(ids):
                    raise ValueError('serve.token_ids: expected integer token IDs')
                if ids:
                    if not tokens:
                        out.update(first_packet_ms=packet_ms, ttft_ms=packet_ms, first_batch_tokens=len(ids))
                    out['last_packet_ms'] = packet_ms
                    tokens.extend(ids)
    finally:
        out['elapsed_s'] = perf_counter() - start
        later = len(tokens) - out['first_batch_tokens']
        if later:
            out['tpot_ms'] = (out['last_packet_ms'] - out['first_packet_ms']) / later
    if (not done or not isinstance(usage, dict) or type(usage.get('completion_tokens')) is not int
            or not len(tokens) == usage['completion_tokens'] == output_tokens > 0):
        raise RuntimeError('serve.completion_tokens: incomplete stream or wrong output length')
    if type(usage.get('prompt_tokens')) is not int or usage['prompt_tokens'] != len(out['prompt_token_ids']):
        raise ValueError('serve.prompt_tokens: usage disagrees with returned IDs')
    out['input_tokens'] = usage['prompt_tokens']
    return out


def measure_cuda(work=None, *, warmup=3, repeats=5, prepare=None, on_start=None, on_measured=None, on_sample=None):
    """prepare(warming, number) 返回本次工作和计时外的校验；只发布校验通过的正式样本。"""
    from time import perf_counter

    import torch

    if warmup < 1 or repeats < 1:
        raise ValueError("至少预热和测量各一轮")
    device = torch.cuda.current_device()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    rows = []
    with torch.inference_mode():
        start.record()
        stop.record()
        for warming, amount in ((True, warmup), (False, repeats)):
            for number in range(1, amount + 1):
                if on_start:
                    on_start(warming, number)
                run, validate = prepare(warming, number) if prepare else (work, None)
                if warming:
                    result = run()
                else:
                    torch.cuda.synchronize(device)
                    baseline = torch.cuda.memory_allocated(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    t0 = perf_counter()
                    start.record()
                    result = run()
                    stop.record()
                    torch.cuda.synchronize(device)
                    wall_ms = 1000 * (perf_counter() - t0)
                    row = {
                        "repeat": number, "cuda_ms": start.elapsed_time(stop), "wall_ms": wall_ms,
                        "allocated_before_bytes": baseline,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                    }
                    if on_measured:
                        on_measured(row)
                evidence = validate(result) if validate else None
                if not warming:
                    if evidence:
                        row.update(evidence)
                    rows.append(row)
                    if on_sample:
                        on_sample(row)
                del result, run, validate
    return rows


def load_qwen(path, *, device="cuda"):
    """从已下载的固定快照加载模型。Qwen 前向辅助函数使用 Transformers 4.57.3。"""
    import torch
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
    ).to(device).eval()


def qwen_forward(model, token_ids, cache=None, *, logits_to_keep=0):
    """单条无填充序列的前向。仅传尚未写入 cache 的 Token，调用会更新 cache。"""
    import torch
    from transformers import DynamicCache

    ids = torch.as_tensor(token_ids, dtype=torch.long, device=model.device)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    if ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1]:
        raise ValueError("只接受一条非空、无填充的 Token 序列")
    if cache is None:
        cache = DynamicCache(config=model.config)
    offset = cache.get_seq_length()
    total = offset + ids.shape[1]
    positions = torch.arange(offset, total, device=ids.device)
    with torch.inference_mode():
        return model(
            input_ids=ids, past_key_values=cache, use_cache=True,
            cache_position=positions, attention_mask=ids.new_ones((1, total)),
            logits_to_keep=logits_to_keep,
        )


def qwen_greedy(model, prompt, output_tokens):
    """逐 Token 的同层贪心参考，也可用于从 0.6B 生成一轮候选。"""
    if not len(prompt) or output_tokens < 0:
        raise ValueError("输入必须非空，输出上限不得为负")
    if not output_tokens:
        return []
    cache = qwen_forward(model, prompt[:-1], logits_to_keep=1).past_key_values if len(prompt) > 1 else None
    pending = prompt[-1:]
    generated = []
    for _ in range(output_tokens):
        step = qwen_forward(model, pending, cache, logits_to_keep=1)
        token = step.logits[0, -1].argmax().item()
        generated.append(token)
        pending = [token]
        cache = step.past_key_values
    return generated


def capture_qwen_qkv(model, token_ids, layer_idx):
    """从一次 Qwen 前向取出指定层 RoPE 之后的 Q/K/V，保持参考注意力路径。"""
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import sdpa_mask

    tensors = []

    def capture(module, query, key, value, attention_mask, **kwargs):
        if module.layer_idx == layer_idx:
            tensors.extend(t[0].detach().contiguous() for t in (query, key, value))
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)

    name = "inference_lab_capture"
    original = model.config._attn_implementation
    AttentionInterface.register(name, capture)
    AttentionMaskInterface.register(name, sdpa_mask)
    try:
        model.set_attn_implementation(name)
        qwen_forward(model, token_ids, logits_to_keep=1)
    finally:
        model.set_attn_implementation(original)
    if len(tensors) != 3:
        raise ValueError(f"未捕获到第 {layer_idx} 层的唯一一组 Q/K/V")
    result = tuple(tensors)
    tensors.clear()
    return result
