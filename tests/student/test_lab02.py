import pytest
from inference_labs.kv_cases import (
    build_paged,
    check_paged_lifecycle,
    replay_paged,
    sdpa,
)
from inference_labs.lab02_paged import PagedKV

pytestmark = pytest.mark.student
torch = pytest.importorskip("torch")


@pytest.mark.parametrize("block", [2, 4])
def test_noncontiguous_and_partial_pages(block):
    rng = torch.Generator().manual_seed(5)
    k = torch.randn((2, 11, 8), generator=rng)
    v = torch.randn((2, 11, 8), generator=rng)
    q = torch.randn((4, 3, 8), generator=rng)
    pool = build_paged(k, v, block, fragmented=True)
    table = tuple(pool.tables["q"])
    assert len(table) >= 2 and all(x % 2 == 0 for x in table)
    torch.testing.assert_close(pool.attention("q", q), sdpa(q, k, v))
    rotated = table[1:] + table[:1]
    pool.k_pages[list(rotated)] = pool.k_pages[list(table)]
    pool.v_pages[list(rotated)] = pool.v_pages[list(table)]
    pool.tables["q"] = type(pool.tables["q"])(rotated)
    torch.testing.assert_close(pool.attention("q", q), sdpa(q, k, v))
    # 留一页空闲，但不足以完成追加；失败不得扣页，也不得改写任一请求。
    pool.close(next(req for req in pool.tables if req != "q"))
    tables = {req: tuple(pages) for req, pages in pool.tables.items()}
    lengths, free = dict(pool.lengths), set(pool.free)
    before_k, before_v = pool.k_pages.clone(), pool.v_pages.clone()
    appended = pool.append("q", k, v)
    assert appended is False
    assert {req: tuple(pages) for req, pages in pool.tables.items()} == tables
    assert pool.lengths == lengths and pool.free == free
    torch.testing.assert_close(pool.k_pages, before_k, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(pool.v_pages, before_v, rtol=0, atol=0, equal_nan=True)
    pool.close("q")
    assert set(rotated) <= pool.free and "q" not in pool.tables


def test_multi_request_replay_fragmentation():
    k = torch.ones((2, 35, 4))
    v = torch.ones((2, 35, 4))
    r8 = replay_paged(k, v, 8)
    r16 = replay_paged(k, v, 16)
    r32 = replay_paged(k, v, 32)
    assert (r8["allocation_failures"], r16["allocation_failures"], r32["allocation_failures"]) == (0, 1, 3)
    assert [r["failed_append_calls"] for r in (r8, r16, r32)] == [0, 2, 5]
    assert r32["peak_used_slots"] == 82
    assert r8["peak_tail_waste_slots"] < r16["peak_tail_waste_slots"] < r32["peak_tail_waste_slots"]


def test_missing_request_cannot_be_closed():
    pools = torch.empty((1, 1, 2, 2))
    pager = PagedKV(pools, pools.clone())
    with pytest.raises(KeyError):
        pager.close("missing")


def test_physical_value_mutation_and_request_isolation():
    check_paged_lifecycle(torch.zeros(1, 8, 4), 4)
