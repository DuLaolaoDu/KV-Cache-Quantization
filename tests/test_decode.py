from types import SimpleNamespace

import pytest
from inference_labs import decode


@pytest.mark.parametrize("mode", ["batch", "serial"])
def test_rejection_crops_cache_and_feedback_changes_k(monkeypatch, mode):
    torch = pytest.importorskip("torch")

    class Cache:
        def __init__(self):
            self.ids = []

        def crop(self, size):
            del self.ids[size:]

        def get_seq_length(self):
            return len(self.ids)

    def forward(_model, ids, cache=None, *, logits_to_keep=0):
        cache = Cache() if cache is None else cache
        logits = torch.zeros(1, len(ids), 10)
        for i, token in enumerate(ids):
            cache.ids.append(token)
            logits[0, i, sum(cache.ids) % 10] = 1
        if logits_to_keep:
            logits = logits[:, -logits_to_keep:]
        return SimpleNamespace(logits=logits, past_key_values=cache)

    monkeypatch.setattr(decode, "qwen_forward", forward)
    target = SimpleNamespace(device=SimpleNamespace(type="cpu"))

    def policy(_history, observations):
        return 0 if observations else 4

    def propose(_history, limit):
        assert limit == 4
        return [3, 9, 8, 7]

    result = decode.generate(target, [1, 2], 5, propose, policy, mode=mode)
    assert result["output_ids"] == [3, 6, 2, 4, 8]
    rounds = result["rounds"]
    assert [item["selected_k"] for item in rounds] == [4, 0, 0, 0]
    assert [item["target_cache_tokens"] for item in rounds] == [3, 4, 5, 6]
    assert rounds[0]["accepted"] == rounds[0]["rejected_at"] == 1


def test_neural_draft_merges_catchup_into_first_proposal_step(monkeypatch):
    torch = pytest.importorskip("torch")

    class Cache:
        def __init__(self):
            self.ids = []

        def crop(self, size):
            del self.ids[size:]

    calls = []

    def forward(_model, ids, cache=None, *, logits_to_keep=0):
        assert logits_to_keep == 1
        cache = Cache() if cache is None else cache
        calls.append(list(ids))
        cache.ids.extend(ids)
        logits = torch.zeros(1, 1, 20)
        logits[0, 0, len(cache.ids)] = 1
        return SimpleNamespace(logits=logits, past_key_values=cache)

    monkeypatch.setattr(decode, "qwen_forward", forward)
    drafter = decode.NeuralDraft(SimpleNamespace())

    # 首轮：直接送入完整 prompt 产出第 1 个候选，K=2 共调用 2 次前向
    assert drafter([10, 11], 2) == [2, 3]
    assert calls == [[10, 11], [2]]

    # 上一轮 2 个候选全接受且目标追加 bonus token 9：合并补算 [3, 9]，K=1 仅调用 1 次前向
    calls.clear()
    assert drafter([10, 11, 2, 3, 9], 1) == [5]
    assert calls == [[3, 9]]

    # 上一轮候选 5 被拒并纠正为 8：裁剪缓存后只送入 [8]，K=2 共调用 2 次前向
    calls.clear()
    assert drafter([10, 11, 2, 3, 9, 8], 2) == [6, 7]
    assert calls == [[8], [6]]
