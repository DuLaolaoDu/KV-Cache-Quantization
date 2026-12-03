"""教师驱动：同一 Qwen 前向路径比较逐 Token、批量验证和不同提议策略。"""

from dataclasses import asdict
from itertools import takewhile
from time import perf_counter

from .contracts import Decision, Observation
from .inference_lab_tools import qwen_forward
from .results import strict_int


def reference_verify(draft, target_ids, *, budget=None):
    """实验 05、06 可直接使用。对照用，不能作为实验 04 的自主实现。"""
    equal = takewhile(lambda pair: pair[0] == pair[1], zip(draft, target_ids))
    accepted = sum(1 for _ in equal)
    if budget is not None and budget <= accepted:
        return Decision(tuple(draft[:budget]), budget)
    return Decision(tuple(target_ids[:accepted + 1]), accepted, accepted if accepted < len(draft) else None)


def synchronize(model):
    if model.device.type == "cuda":
        import torch

        torch.cuda.synchronize(model.device)


class NeuralDraft:
    """Qwen3-0.6B 教师提议器。前一轮拒绝后仅保留仍正确的缓存前缀。"""

    def __init__(self, model):
        self.model = model
        self.cache = None
        self.cached_ids = []

    def __call__(self, history, limit):
        if not limit:
            return []
        committed_prefix = history[:-1]
        keep = sum(1 for _ in takewhile(
            lambda pair: pair[0] == pair[1], zip(self.cached_ids, committed_prefix)
        ))
        if self.cache is not None:
            self.cache.crop(keep)
        pending = history[keep:]
        proposals = []
        for _ in range(limit):
            step = qwen_forward(self.model, pending, self.cache, logits_to_keep=1)
            token = int(step.logits[0, -1].argmax().item())
            self.cache = step.past_key_values
            proposals.append(token)
            pending = [token]
        self.cached_ids = [*history, *proposals[:-1]]
        return proposals


def predictions(target, inputs, cache, mode):
    if mode == "batch":
        step = qwen_forward(target, inputs, cache)
        return step.logits[0].argmax(dim=-1).tolist(), step.past_key_values
    if mode == "serial":
        import torch

        ids = []
        for token in inputs:
            step = qwen_forward(target, [token], cache, logits_to_keep=1)
            ids.append(step.logits[0, -1].argmax())
            cache = step.past_key_values
        return torch.stack(ids).tolist(), cache
    raise ValueError(f"未知验证模式：{mode}")


def token_ids(value, field):
    if isinstance(value, (dict, str, bytes)):
        raise TypeError(f"{field} 必须是 Token ID 序列")
    try:
        items = iter(value)
    except TypeError as exc:
        raise TypeError(f"{field} 必须是 Token ID 序列") from exc
    ids = [strict_int(t, f"{field}[{i}]") for i, t in enumerate(items)]
    if any(token < 0 for token in ids):
        raise ValueError(f"{field} 必须是非负 Token ID")
    return ids


def checked_decision(value, topic):
    if not isinstance(value, Decision):
        raise TypeError(f"{topic} verify 必须返回 Decision")
    return Decision(tuple(token_ids(value.tokens, f"{topic} Decision.tokens")),
                    strict_int(value.accepted, f"{topic} Decision.accepted"),
                    None if value.rejected_at is None else strict_int(value.rejected_at, f"{topic} Decision.rejected_at"))


def verify_rounds(sample):
    """在停止请求计时之后，用教师预测重建本轮应提交的完整前缀。"""
    for i, row in enumerate(sample["rounds"], 1):
        expected = reference_verify(row["draft_ids"], row["target_ids"])
        if (row["accepted"], row["rejected_at"], tuple(row["committed_ids"])) != (
                expected.accepted, expected.rejected_at, expected.tokens):
            raise ValueError(f"04 第 {i} 轮验证错误：应接受 {expected.accepted}，"
                             f"首拒 {expected.rejected_at}，提交 {list(expected.tokens)}")


def generate(target, prompt, output_tokens, propose, select_k,
             *, verify=reference_verify, mode="batch", factories=False, topic="04–06"):
    """单条生成、固定输出长度；同一次调用包含相同的 Prefill 边界。

    target cache 始终覆盖 history[:-1]。切分计时在同设备同步。
    """
    if len(prompt) < 2 or output_tokens < 1:
        raise ValueError("至少两个输入 Token 和一个输出 Token")
    if mode not in {"serial", "batch"}:
        raise ValueError(f"未知验证模式：{mode}")
    synchronize(target)
    if target.device.type == "cuda":
        import torch
        torch.cuda.reset_peak_memory_stats(target.device)
    start = perf_counter()
    if factories:
        propose, select_k = propose(), select_k()
        synchronize(target)
    setup_ms = 1000 * (perf_counter() - start)
    cache = qwen_forward(target, prompt[:-1], logits_to_keep=1).past_key_values
    synchronize(target)
    history, observations, records = list(prompt), [], []
    first_ready = None
    try:
        while len(history) - len(prompt) < output_tokens:
            remaining = output_tokens - (len(history) - len(prompt))
            t0 = perf_counter()
            requested = strict_int(select_k(history.copy(), tuple(observations)), f"{topic} selected_k")
            if requested not in {0, 1, 2, 4}:
                raise ValueError(f"{topic} selected_k 只能是 0、1、2 或 4")
            policy_ms = 1000 * (perf_counter() - t0)
            effective = min(requested, remaining - 1)
            t0 = perf_counter()
            draft = token_ids(propose(history.copy(), effective), f"{topic} draft_ids") if effective else []
            synchronize(target)
            draft_ms = 1000 * (perf_counter() - t0)
            if len(draft) > effective:
                raise ValueError("候选长度超过预算")

            t0 = perf_counter()
            ids, cache = predictions(target, [history[-1], *draft], cache, mode)
            decision = checked_decision(verify(draft.copy(), ids.copy(), budget=remaining), topic)
            if not (0 <= decision.accepted <= len(draft)
                    and len(decision.tokens) == decision.accepted + 1 <= remaining):
                raise ValueError("验证器未提交合法的候选前缀和一个纠正/额外 Token")
            history.extend(decision.tokens)
            cache.crop(len(history) - 1)
            synchronize(target)
            ready = perf_counter()
            first_ready = ready if first_ready is None else first_ready
            elapsed_verify = 1000 * (ready - t0)
            observation = Observation(requested, len(draft), decision.accepted,
                                      len(decision.tokens), draft_ms, elapsed_verify)
            observations.append(observation)
            records.append({
                **asdict(observation), "effective_k": effective, "policy_ms": policy_ms,
                "draft_ids": draft, "target_ids": ids, "committed_ids": list(decision.tokens),
                "rejected_at": decision.rejected_at,
                "target_cache_tokens": strict_int(cache.get_seq_length(), f"{topic} target_cache_tokens"),
                "emitted_at_s": ready - start,
            })
    except (Exception, KeyboardInterrupt) as exc:
        if records:
            # Only fully emitted rounds are durable evidence; an unfinished request has no throughput.
            exc.partial_sample = {
                "output_ids": [token for row in records for token in row["committed_ids"]],
                "rounds": records, "setup_ms": setup_ms,
                "ttft_ms": 1000 * records[0]["emitted_at_s"],
                "last_commit_s": records[-1]["emitted_at_s"],
            }
        raise

    n_after_first = output_tokens - observations[0].committed
    elapsed = ready - start
    return {
        "output_ids": history[len(prompt):],
        "elapsed_s": elapsed, "setup_ms": setup_ms,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(target.device) if target.device.type == "cuda" else None,
        "ttft_ms": 1000 * (first_ready - start),
        "tpot_ms": 1000 * (ready - first_ready) / n_after_first if n_after_first else None,
        "output_tok_s": output_tokens / elapsed,
        "rounds": records,
    }
