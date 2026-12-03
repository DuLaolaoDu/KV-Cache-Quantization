from functools import partial

import pytest
from inference_labs.inference_lab_tools import qwen_forward
from inference_labs.kv_cases import checked_prefill
from inference_labs.lab03_prefix import PrefixCache, prefill

pytestmark = pytest.mark.student


def expect(actual, expected):
    # lookup、insert 和 evict 会修改缓存；即使 Python 使用 -O 也要执行这些调用。
    if actual != expected:
        raise AssertionError(f"{actual!r} != {expected!r}")


def test_context_and_partial_share():
    cache = PrefixCache(capacity=4, block_size=2)
    expect(cache.lookup("a", [1, 2, 9, 9, 7]), ())
    ids = cache.insert("a", ["ctx12", "ctx1299"])
    expect(cache.lookup("b", [1, 2, 9, 9, 8]), ids)
    expect(cache.lookup("c", [1, 2, 8, 8]), ids[:1])
    expect(cache.lookup("other", [3, 4]), ())
    different = cache.insert("other", ["ctx34"])
    expect(cache.lookup("with-other-parent", [3, 4, 9, 9]), different)
    expect(cache.lookup("other-tenant", [1, 2, 9, 9], "tenant-b"), ())


def test_shared_lifetime_and_id_reuse():
    cache = PrefixCache(capacity=1, block_size=2)
    expect(cache.lookup("a", [1, 2]), ())
    first = cache.insert("a", ["old"])
    expect(cache.lookup("b", [1, 2]), first)
    cache.release("a")
    expect(cache.evict(), None)
    expect(cache.lookup("c", [3, 4]), ())
    with pytest.raises(MemoryError):
        cache.insert("c", ["new"])
    assert cache.pool.read(first[0]) == "old"
    cache.release("b")
    expect(cache.evict(), first[0])
    expect(cache.insert("c", ["new"]), first)
    expect(cache.lookup("stale", [1, 2]), ())
    cache.release("c")
    expect(cache.lookup("d", [5, 6]), ())
    expect(cache.insert("d", ["auto-evicted"]), first)
    assert cache.pool.read(first[0]) == "auto-evicted"
    expect(cache.lookup("stale-c", [3, 4]), ())


def test_interleaved_registration_acquires_two_references_to_one_block():
    cache = PrefixCache(capacity=1, block_size=2)
    for req in ('a', 'b'):
        expect(cache.lookup(req, [1, 2]), ())
    physical = cache.insert('a', ['original'])
    expect(cache.insert('b', ['duplicate']), physical)
    assert cache.pool.read(physical[0]) == 'original' and not cache.pool.free
    cache.release('a')
    expect(cache.evict(), None)
    cache.release('b')
    expect(cache.evict(), physical[0])


def test_failed_multi_block_registration_leaves_no_partial_index_or_reference():
    cache = PrefixCache(capacity=1, block_size=2)
    expect(cache.lookup('too-large', [1, 2, 3, 4]), ())
    free, payloads = set(cache.pool.free), dict(cache.pool.payloads)
    with pytest.raises(MemoryError):
        cache.insert('too-large', ['first', 'second'])
    assert cache.pool.free == free and cache.pool.payloads == payloads
    expect(cache.lookup('probe', [1, 2]), ())
    block, = cache.insert('probe', ['fresh'])
    cache.release('probe')
    expect(cache.evict(), block)  # 失败请求没有悄悄持有这个 ID。
    cache.release('too-large')


def test_prefill_cpu_work_and_suffix_logits():
    import torch
    import transformers

    assert transformers.__version__ == "4.57.3", "本测试需要课程 models 依赖 transformers==4.57.3"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        config = transformers.Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32,
                                          num_hidden_layers=2, num_attention_heads=2,
                                          num_key_value_heads=1, head_dim=8)
        model = transformers.Qwen3ForCausalLM(config).cpu().eval()

    # 三个不同后缀：不能靠复用 seed 请求的 Logits 过关。
    prefix = list(range(1, 33))
    cache = PrefixCache(capacity=4, block_size=16)
    prefill(model, cache, "seed", prefix + [33, 34, 35], logits_to_keep=3)
    for request, ids, want_reused, want_forwarded in (
        ("hot", prefix + [36, 37, 38], 32, 3),
        ("cold", [40, *prefix[1:], 39, 38, 37], 0, 35),
    ):
        reference = qwen_forward(model, ids, logits_to_keep=3).logits
        run = partial(prefill, model, cache, request, ids, logits_to_keep=3)
        # 与 GPU 驱动一样监听真实模型前向；不能只检查学生自报的复用数。
        logits, reused, forwarded = checked_prefill(model, run, len(ids), want_reused, reference)
        assert (reused, forwarded) == (want_reused, want_forwarded)
        torch.testing.assert_close(logits, reference, rtol=1e-4, atol=1e-5)
