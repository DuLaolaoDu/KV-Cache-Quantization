"""教师 GPU 验证和测量：实验 01–03。"""

import random
from contextlib import contextmanager
from functools import partial
from math import isfinite
from time import perf_counter

from .inference_lab_tools import capture_qwen_qkv, measure_cuda, qwen_forward
from .lab01_quant import QuantizedKV, dequantize, quantize
from .lab02_paged import PagedKV
from .lab03_prefix import PrefixCache, prefill
from .results import checkpoint, progress, strict_int


def seeded_ids(length, seed):
    return random.Random(seed).choices(range(1000, 12000), k=length)


def nbytes(tensor):
    return tensor.numel() * tensor.element_size()


def rel_error(actual, expected):
    norm = expected.float().norm().item()
    diff = (actual.float() - expected.float()).norm().item()
    return diff / max(norm, 1e-12)


def sdpa(q, k, v):
    """连续参考；显式处理 GQA 和后缀 Query 的绝对位置。"""
    import torch

    s, n = k.shape[-2], q.shape[-2]
    mask = torch.arange(s, device=q.device) <= torch.arange(s - n, s, device=q.device)[:, None]
    groups = q.shape[0] // k.shape[0]
    return torch.nn.functional.scaled_dot_product_attention(
        q[None], k.repeat_interleave(groups, dim=0)[None],
        v.repeat_interleave(groups, dim=0)[None], attn_mask=mask,
    )[0]


GRAINS = ("tensor", "head")


@contextmanager
def start_case(out, case_id, **fields):
    started = perf_counter()
    case = {"id": case_id, **fields}
    out["cases"].append(case)
    progress(case_id=case_id, stage="correctness", repeat=None)
    try:
        yield case
    finally:
        case["wall_s"] = perf_counter() - started
        checkpoint()


def timed(case, stage, repeats, work=None, *, prepare=None, check=None):
    case[stage] = []

    def begin(warming, number):
        progress(case_id=case["id"], stage=f"{stage}.warmup" if warming else stage,
                 repeat=None if warming else number)

    def measured(row):
        case["pending"] = {"stage": stage, **row}
        checkpoint()

    def save(row):
        case.pop("pending", None)
        case[stage].append(row)
        checkpoint()

    measure_cuda(work, repeats=repeats, prepare=prepare or (lambda *_: (work, check)),
                 on_start=begin, on_measured=measured, on_sample=save)


def query_check(queries, lengths):
    if not 1 <= queries <= min(lengths):
        raise ValueError(f"Query 数必须在 1 至 {min(lengths)} 之间，实际为 {queries}")


def shape_fields(q, k, v):
    return {"queries": q.shape[-2], "q_shape": list(q.shape),
            "k_shape": list(k.shape), "v_shape": list(v.shape)}


def check_close(result, expected):
    import torch

    torch.testing.assert_close(result, expected, rtol=.03, atol=.03)


def validate_storage(storage, src, grain, dtype):
    import torch

    wanted_scale = () if grain == "tensor" else (src.shape[0], 1, 1)
    if not isinstance(storage, QuantizedKV):
        raise TypeError("实验 01 quantize 返回值须为 QuantizedKV")
    if not isinstance(storage.codes, torch.Tensor) or not isinstance(storage.scale, torch.Tensor):
        raise TypeError("实验 01 codes、scale 必须为张量")
    if (storage.codes.dtype != dtype or storage.codes.shape != src.shape
            or storage.scale.dtype != torch.float32 or storage.scale.shape != wanted_scale
            or not (storage.codes.device == storage.scale.device == src.device)
            or not torch.isfinite(storage.scale).all() or not (storage.scale > 0).all()):
        raise ValueError("实验 01 codes 或 scale 的类型、形状、设备或数值无效")


def error_norms(actual, reference):
    diff = (actual.float() - reference.float()).norm().item()
    norm = reference.float().norm().item()
    return {"diff_norm": diff if isfinite(diff) else None, "reference_norm": norm if isfinite(norm) else None}


def fp8_stage(case, q, k, v, expected, grain, dtype, limits, repeats, seed):
    import torch

    def encode(x, y):
        return quantize(x, grain, dtype), quantize(y, grain, dtype)

    def verify_storage(pair):
        for storage, src in zip(pair, (k, v), strict=True):
            validate_storage(storage, src, grain, dtype)

    def restore(pair):
        return tuple(dequantize(storage, src.dtype) for storage, src in zip(pair, (k, v), strict=True))

    payload = encode(k.clone(), v.clone())
    verify_storage(payload)
    dk, dv = restore(payload)
    for actual, gold in ((dk, k), (dv, v)):
        if not isinstance(actual, torch.Tensor) or (actual.dtype, actual.device, actual.shape) != (gold.dtype, gold.device, gold.shape):
            raise TypeError("实验 01 dequantize 返回值必须匹配 K/V 张量形状、设备和 dtype")
    dk, dv = dk.clone(), dv.clone()  # 保留独立的缓存命中基准，即便学生复用临时缓冲区。
    restored = sdpa(q, dk, dv)
    comparisons = {"k_rel_l2": (dk, k), "v_rel_l2": (dv, v), "attention_rel_l2": (restored, expected)}
    case["error_norms"] = {key: error_norms(*pair) for key, pair in comparisons.items()}
    correct = True
    for key, norms in case["error_norms"].items():
        value = None if None in norms.values() else norms["diff_norm"] / max(norms["reference_norm"], 1e-12)
        case[key] = value
        correct = correct and value is not None and value <= limits[key]
    case.update(correct=correct, stored_bytes=sum(nbytes(t) for p in payload for t in (p.codes, p.scale)))
    checkpoint()
    if not correct:
        return

    def prepare_encode(*_):
        return partial(encode, k.clone(), v.clone()), verify_storage

    rng = torch.Generator(device=k.device).manual_seed(seed)

    def prepare_read(with_attention, warming, number):
        # FP8 两种课程格式均用最高位表示符号；每次生成新的量化载荷，不调用学生解码预填答案。
        inputs, refs = [], []
        for storage, verified in zip(payload, (dk, dv), strict=True):
            mask = torch.randint(0, 2, storage.codes.shape, dtype=torch.uint8, device=k.device, generator=rng)
            bits = storage.codes.view(torch.uint8) ^ (mask << 7)
            inputs.append(QuantizedKV(bits.view(dtype), storage.scale.clone()))
            refs.append(torch.where(mask.bool(), -verified, verified))
        wanted = sdpa(q, *refs) if with_attention else refs

        def run():
            pair = restore(inputs)
            return sdpa(q, *pair) if with_attention else pair

        def validate(actual):
            if with_attention:
                check_close(actual, wanted)
            else:
                for found, ref in zip(actual, wanted, strict=True):
                    check_close(found, ref)

        return run, validate

    timed(case, "encode", repeats, prepare=prepare_encode)
    timed(case, "decode", repeats, prepare=partial(prepare_read, False))
    case["cached_bf16_stored_bytes"] = case["stored_bytes"] + nbytes(dk) + nbytes(dv)
    timed(case, "cached_bf16_attention", repeats, partial(sdpa, q, dk, dv), check=lambda x: check_close(x, restored))
    timed(case, "decode_then_attention", repeats, prepare=partial(prepare_read, True))


def lab01(model, args, out):
    import torch

    dtype = getattr(torch, args.fp8)
    kv_limit = {"float8_e4m3fn": .10, "float8_e5m2": .20}[args.fp8]
    limits = {"k_rel_l2": kv_limit, "v_rel_l2": kv_limit, "attention_rel_l2": .50}
    out["fp8_rel_l2_limits"] = limits
    lengths = (64,) if args.smoke else (512, 2048, 4096)
    query_check(args.queries, lengths)
    out["requests"] = [{"id": f"length-{n}", "prompt": seeded_ids(n, args.seed)} for n in lengths]
    for request in out["requests"]:
        ids = request["prompt"]
        for layer in args.layers[:1] if args.smoke else args.layers:
            progress(case_id=f"{len(ids)}-layer-{layer}", stage="capture", repeat=None)
            q, k, v = capture_qwen_qkv(model, ids, layer)
            q = q[:, -args.queries:]
            expected = sdpa(q, k, v)
            common = dict(length=len(ids), layer=layer, **shape_fields(q, k, v))
            name = f"{len(ids)}-layer-{layer}"
            with start_case(out, f"{name}-bf16", **common, variant="bf16", stored_bytes=nbytes(k) + nbytes(v)) as base:
                timed(base, "attention", args.repeats, partial(sdpa, q, k, v), check=partial(check_close, expected=expected))
            for grain in GRAINS:
                with start_case(out, f"{name}-{grain}", **common, variant=grain) as case:
                    fp8_stage(case, q, k, v, expected, grain, dtype, limits, args.repeats, args.seed)
    failed = [c["id"] for c in out["cases"] if c.get("correct") is False]
    if failed:
        progress(case_id=failed[0], failed_conditions=failed, stage="correctness", repeat=None)
        raise ValueError("FP8 正确性未通过：已保留各条件误差，失败条件未计时")


def append_or_fail(pager, req, k, v):
    if pager.append(req, k, v) is not True:
        raise ValueError(f"实验 02 append({req!r}) 未成功")


def verify_slots(pager, req, k, v):
    import torch

    length = k.shape[-2]
    table = pager.tables[req]
    if (pager.lengths[req] != length or len(table) != (length + pager.block_size - 1) // pager.block_size
            or len(set(table)) != len(table) or any(not 0 <= page < pager.k_pages.shape[0] for page in table)):
        raise ValueError("实验 02 页表或有效长度与实际输入不一致")
    for pool, gold in ((pager.k_pages, k), (pager.v_pages, v)):
        physical = pool[list(table)].transpose(0, 1).flatten(1, 2)[:, :length]
        torch.testing.assert_close(physical, gold, rtol=0, atol=0, msg="实验 02 跨页追加未写对实际物理槽")


def build_paged(k, v, block_size, *, fragmented=False):
    pages = (k.shape[-2] + block_size - 1) // block_size
    shape = (pages * (2 if fragmented else 1), k.shape[0], block_size, k.shape[-1])
    pager = PagedKV(k.new_full(shape, float("nan")), v.new_full(shape, float("nan")))
    if fragmented:
        for i in range(shape[0]):
            append_or_fail(pager, i, k[:, :block_size], v[:, :block_size])
        for i in range(shape[0]):
            if pager.tables[i][0] % 2 == 0:
                pager.close(i)
    first = min(block_size - 1, k.shape[-2] - 1)
    append_or_fail(pager, "q", k[:, :first], v[:, :first])
    append_or_fail(pager, "q", k[:, first:], v[:, first:])
    verify_slots(pager, "q", k, v)
    return pager


def check_paged_lifecycle(k, block):
    """操纵一个真实物理槽，独立检查读取、失败回滚和关闭另一请求后的隔离。"""
    import torch

    shape = (4, 1, block, k.shape[-1])
    pager = PagedKV(k.new_full(shape, float("nan")), k.new_full(shape, float("nan")))
    length = block + 1
    keys = torch.arange(length, device=k.device, dtype=k.dtype)[None, :, None].expand(1, -1, k.shape[-1]).contiguous()
    values = keys + 2
    q = k.new_zeros((1, 1, k.shape[-1]))  # 均匀权重，单槽变化 length 可观察到 1 的输出偏移。
    append_or_fail(pager, "a", keys[:, :1], values[:, :1])
    append_or_fail(pager, "b", keys[:, :1], values[:, :1])
    append_or_fail(pager, "b", keys[:, 1:], values[:, 1:])
    verify_slots(pager, "b", keys, values)
    check_close(pager.attention("b", q), sdpa(q, keys, values))
    table = tuple(pager.tables["b"])
    pager.v_pages[table[-1], :, 0] += length
    values[:, -1] += length
    expected = sdpa(q, keys, values)
    check_close(pager.attention("b", q), expected)
    before_tables = {name: tuple(pages) for name, pages in pager.tables.items()}
    before_lengths, before_free = dict(pager.lengths), set(pager.free)
    before = [pool.clone() for pool in (pager.k_pages, pager.v_pages)]
    # B 的尾页尚可用，空闲池仍有一页，但整体追加必须失败。
    extra = keys.repeat(1, 2, 1)
    status = pager.append("b", extra, extra)
    if (status is not False or {r: tuple(p) for r, p in pager.tables.items()} != before_tables
            or pager.lengths != before_lengths
            or pager.free != before_free):
        raise ValueError("实验 02 失败追加改变了页表、长度或空闲页")
    for pool, old in zip((pager.k_pages, pager.v_pages), before, strict=True):
        torch.testing.assert_close(pool, old, rtol=0, atol=0, equal_nan=True, msg="实验 02 失败追加改写了物理池")
    pager.close("a")
    if (set(pager.tables) != {"b"} or pager.lengths != {"b": length} or tuple(pager.tables["b"]) != table
            or pager.free != before_free.union(before_tables["a"])):
        raise ValueError("实验 02 关闭 A 改变了 B 的页表、长度或空闲页")
    verify_slots(pager, "b", keys, values)
    check_close(pager.attention("b", q), expected)


def replay_paged(k, v, block_size):
    """每次追加（含失败与重试）或关闭后，分别更新三个峰值。"""
    total_slots = 160
    shape = (total_slots // block_size, k.shape[0], block_size, k.shape[-1])
    pager = PagedKV(k.new_full(shape, float("nan")), v.new_full(shape, float("nan")))
    peaks = {"peak_allocated_slots": 0, "peak_used_slots": 0, "peak_tail_waste_slots": 0}
    failures = 0

    def sample():
        allocated = block_size * sum(map(len, pager.tables.values()))
        used = sum(pager.lengths.values())
        for key, value in (("peak_allocated_slots", allocated), ("peak_used_slots", used),
                           ("peak_tail_waste_slots", allocated - used)):
            peaks[key] = max(peaks[key], value)

    def append(req, start, stop):
        nonlocal failures
        ok = pager.append(req, k[:, start:stop], v[:, start:stop])
        if type(ok) is not bool:
            raise TypeError("实验 02 append 必须返回 bool")
        failures += int(not ok)
        if pager.lengths.get(req, 0) != (stop if ok else start):
            raise ValueError("实验 02 回放追加后的请求长度错误")
        sample()
        return ok

    requests = ("r0", "r1", "r2", "r3")
    for req in requests:
        if not append(req, 0, 16):
            raise ValueError("实验 02 首次建页失败")
    completed, pending = [], []
    for req in requests:
        (completed if append(req, 16, 33) else pending).append(req)
    for req in pending:
        while not append(req, 16, 33):
            if not completed:
                raise ValueError("实验 02 回收后仍无法完成追加")
            pager.close(completed.pop(0))
            sample()
        completed.append(req)
    return {"pool_capacity_slots": total_slots, **peaks,
            "allocation_failures": len(pending), "failed_append_calls": failures}


def lab02(model, args, out):
    lengths = (35,) if args.smoke else (511, 2047)
    query_check(args.queries, lengths)
    for length in lengths:
        progress(case_id=f"{length}-layer-{args.layers[0]}", stage="capture", repeat=None)
        q, k, v = capture_qwen_qkv(model, seeded_ids(length, args.seed), args.layers[0])
        for width in dict.fromkeys((1, args.queries)):
            queries = q[:, -width:]
            expected = sdpa(queries, k, v)
            common = dict(length=length, layer=args.layers[0], **shape_fields(queries, k, v))
            name = f"{length}-queries-{width}"
            with start_case(out, f"{name}-contiguous", **common, variant="contiguous", kv_bytes=nbytes(k) + nbytes(v)) as base:
                timed(base, "attention", args.repeats, partial(sdpa, queries, k, v), check=partial(check_close, expected=expected))
            for b in (8, 16, 32):
                with start_case(out, f"{name}-block-{b}", **common, variant="paged", block=b) as case:
                    check_paged_lifecycle(k, b)
                    stress = build_paged(k, v, b, fragmented=True)
                    check_close(stress.attention("q", queries), expected)
                    original = tuple(stress.tables["q"])
                    rotated = original[1:] + original[:1]
                    stress.k_pages[list(rotated)] = stress.k_pages[list(original)]
                    stress.v_pages[list(rotated)] = stress.v_pages[list(original)]
                    stress.tables["q"] = type(stress.tables["q"])(rotated)
                    check_close(stress.attention("q", queries), expected)
                    case["fragmented_pool_bytes"] = nbytes(stress.k_pages) + nbytes(stress.v_pages)
                    timed(case, "fragmented_attention", args.repeats, partial(stress.attention, "q", queries),
                          check=partial(check_close, expected=expected))
                    del stress
                    pager = build_paged(k, v, b)
                    actual = pager.attention("q", queries)
                    check_close(actual, expected)
                    case.update(block_table_length=len(pager.tables["q"]), used_slots=length,
                                allocated_slots=b * len(pager.tables["q"]), kv_bytes=nbytes(pager.k_pages) + nbytes(pager.v_pages),
                                attention_rel_l2=rel_error(actual, expected), replay=replay_paged(k, v, b))
                    timed(case, "attention", args.repeats, partial(pager.attention, "q", queries),
                          check=partial(check_close, expected=expected))


PREFIX_RTOL = .05
PREFIX_ATOL = .15
PREFIX_REL_L2_LIMIT = .05


def check_prefix_logits(actual, reference):
    import torch

    torch.testing.assert_close(actual, reference, rtol=PREFIX_RTOL, atol=PREFIX_ATOL)
    err = rel_error(actual, reference)
    if not isfinite(err) or err > PREFIX_REL_L2_LIMIT:
        raise ValueError(f"实验 03 Logits 相对 L2 误差超限：{err}")
    return err


def check_first_token(pred_id, ref_logits):
    ref_last = ref_logits[0, -1]
    if not 0 <= pred_id < ref_last.shape[0]:
        raise ValueError(f"实验 03 首 Token ID 越界：{pred_id}")
    ref_id = int(ref_last.argmax().item())
    if pred_id != ref_id:
        ref_top = float(ref_last[ref_id].item())
        margin = float((ref_last[ref_id] - ref_last[pred_id]).item())
        if not isfinite(margin) or margin > PREFIX_ATOL + PREFIX_RTOL * abs(ref_top):
            raise AssertionError(f"实验 03 首 Token 不一致：实测 {pred_id}，参考 {ref_id}，参考分差 {margin:.4g}")
    return {"first_token_id": pred_id, "reference_first_token_id": ref_id, "first_token_match": pred_id == ref_id}


def checked_prefill(model, work, prompt_length, expected_reuse, reference):
    """在计时外采集模型收到的输入长度及前向前的缓存长度。"""
    calls = []

    def observe(_model, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None or ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
            raise ValueError("实验 03 前向只接受单请求 input_ids [1,T]，T 必须大于 0")
        cache = kwargs.get("past_key_values")
        calls.append((int(cache.get_seq_length()) if cache is not None else 0, ids.shape[-1]))

    with model.register_forward_pre_hook(observe, with_kwargs=True):
        logits, reported = work()
    reported = strict_int(reported, "实验 03 prefill.reused_tokens")
    if not calls:
        raise ValueError("未观察到目标模型前向，无法核实前缀复用")
    reused = calls[0][0]
    forwarded = 0
    for offset, width in calls:
        if offset != reused + forwarded:
            raise ValueError(f"目标模型前向位置不连续：{calls}")
        forwarded += width
    if reported != reused or reused != expected_reuse or reused + forwarded != prompt_length:
        raise ValueError(f"前缀工作量不符：模型缓存 {reused}，实际前向 {forwarded}，"
                         f"自报复用 {reported}，预期复用 {expected_reuse}，输入 {prompt_length}")
    check_prefix_logits(logits, reference)
    check_first_token(int(logits[0, -1].argmax().item()), reference)
    return logits, reused, forwarded


def prefix_condition(model, out, length, shared, args, case):
    import torch

    name = f"{length}-{'shared' if shared else 'first_token_differs'}"
    prefix = seeded_ids(length, args.seed)
    seed = prefix + [13000, 13001, 13002]
    prefix = prefix.copy()
    if not shared:
        prefix[0] += 20000
    want = length if shared else 0

    def fresh_cache(tag):
        idx = PrefixCache(capacity=length // 16, block_size=16)
        prefill(model, idx, f"{name}-{tag}-seed", seed, logits_to_keep=3)
        return idx

    def confirm(ids, tag, salt, reference):
        cache = fresh_cache(f"{tag}-replay")
        replay_id = f"{name}-{tag}-replay"
        work = partial(prefill, model, cache, replay_id, ids, salt, logits_to_keep=3)
        logits, reused, forwarded = checked_prefill(model, work, len(ids), want, reference)
        token_info = check_first_token(int(logits[0, -1].argmax().item()), reference)
        return {"replay_request_id": replay_id, "reused_tokens": reused, "forwarded_tokens": forwarded,
                "logits_rel_l2": rel_error(logits, reference), **token_info}

    probe = prefix + [13100, 13101, 13102]
    evidence = confirm(probe, "same-domain", None, qwen_forward(model, probe, logits_to_keep=3).logits)
    case.update(evidence, hit_ratio_per_input=evidence["reused_tokens"] / len(probe))
    checkpoint()

    def prepare(stage, cache, warming, number):
        # 每对完整/缓存路径用同一条输入。两种计时指标、预热和不同重复的三词后缀互不相同。
        first_token = stage.endswith("first_token")
        cached = stage.startswith("cached_")
        index = 16 * (number - 1) + 8 * (length == 2048) + 4 * (not shared) + 2 * first_token + int(warming)
        if index >= 1024 ** 3:
            raise ValueError("实验 03 重复数超出可生成的不重复三词后缀数量")
        suffix = [14000 + (index // 1024 ** pos) % 1024 for pos in (2, 1, 0)]
        ids = prefix + suffix
        pair_id = f"{name}-{'first' if first_token else 'prefill'}-{'warm' if warming else 'trial'}-{number}"
        salt = None if shared else f"{pair_id}-cold"
        if not cached:
            def run():
                logits = qwen_forward(model, ids, logits_to_keep=3).logits
                return logits[0, -1].argmax() if first_token else logits

            def verify_full(value):
                if not torch.isfinite(value).all():
                    raise ValueError("实验 03 full 返回非有限值")
                extra = {"first_token_id": int(value.item())} if first_token else {}
                return {"request_id": pair_id, "suffix": suffix, "forwarded_tokens": len(ids), **extra}

            if not warming:
                out["requests"].append({"id": pair_id, "prompt": ids, "warmup": seed})
            return run, verify_full

        ref = qwen_forward(model, ids, logits_to_keep=3).logits
        expected = ref[0, -1].argmax() if first_token else ref

        def run():
            logits, reported = prefill(model, cache, pair_id, ids, salt, logits_to_keep=3)
            return (logits[0, -1].argmax() if first_token else logits), reported

        def verify_cached(value):
            actual, reported = value
            if strict_int(reported, "实验 03 prefill.reused_tokens") != want:
                raise ValueError("实验 03 计时请求复用量与预期不符")
            if first_token:
                check_first_token(strict_int(actual, "实验 03 first_token"), ref)
            else:
                check_prefix_logits(actual, expected)
            replay = confirm(ids, pair_id, salt, ref)
            return {"request_id": pair_id, "suffix": suffix, "salt": salt, **replay}

        return run, verify_cached

    for stage in ("full_prefill", "cached_prefill", "full_first_token", "cached_first_token"):
        progress(case_id=name, stage=f"{stage}.setup", repeat=None)
        cache = fresh_cache(stage) if stage.startswith("cached_") else None
        timed(case, stage, args.repeats, prepare=partial(prepare, stage, cache))


def lab03(model, args, out):
    out["requests"] = []
    for length in ((32,) if args.smoke else (512, 2048)):
        for shared in (True, False):
            name = f"{length}-{'shared' if shared else 'first_token_differs'}"
            with start_case(out, name, prefix_length=length, prompt_tokens=length + 3) as case:
                prefix_condition(model, out, length, shared, args, case)
