import pytest
from inference_labs.contracts import Decision
from inference_labs.lab04_verify import verify_greedy, verify_sample

pytestmark = pytest.mark.student


def test_greedy_budget_and_eos():
    result = verify_greedy([2, 9, 4], [2, 3, 4, 5])
    assert result == Decision((2, 3), 1, 1) and result.correction == 3
    assert verify_greedy([2, 3], [2, 3, 7]) == Decision((2, 3, 7), 2)
    assert verify_greedy([2, 3], [2, 3, 7], budget=1) == Decision((2,), 1)
    assert verify_greedy([2, 3], [2, 3, 7], eos_token_id=2) == Decision((2,), 1)
    with pytest.raises(ValueError):
        verify_greedy([1, 2], [1, 2])


def test_sampling_residual_and_invalid_draft():
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(52)
    p, q = torch.tensor([[0., 5.], [0., 1.]]), torch.tensor([[2., 0.]])
    out = verify_sample([0], p.clone(), q.clone(), generator=rng)
    assert out == Decision((1,), 0, 0)
    with pytest.raises(ValueError):
        verify_sample([1], p.clone(), q.clone(), generator=rng)
    with pytest.raises(ValueError):
        verify_sample([0], p.clone(), q * 0, generator=rng)


def test_sampling_rejects_second_candidate_without_bonus():
    torch = pytest.importorskip("torch")
    p = torch.tensor([[1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
    q = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
    out = verify_sample([0, 1], p.clone(), q.clone(), generator=torch.Generator().manual_seed(52))
    assert out == Decision((0, 2), accepted=1, rejected_at=1)


def test_sampling_preserves_target_distribution():
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(42)
    p, q = torch.tensor([[.2, .3, .5], [1., 0., 0.]]), torch.tensor([[.7, .2, .1]])
    draws = torch.multinomial(q[0], 3000, replacement=True, generator=rng).tolist()
    counts = [0, 0, 0]
    for item in draws:
        out = verify_sample([item], p.clone(), q.clone(), generator=rng)
        counts[out.tokens[0]] += 1
    assert all(abs(c / len(draws) - p[0, t].item()) < .045 for t, c in enumerate(counts))


def test_sampling_all_accepted_bonus_is_uniform():
    torch = pytest.importorskip("torch")
    rng = torch.Generator().manual_seed(1729)
    p = torch.tensor([[1., 0., 0.], [1/3, 1/3, 1/3]])
    q = p[:1].clone()
    counts = [0, 0, 0]
    for _ in range(3000):
        decision = verify_sample([0], p.clone(), q.clone(), generator=rng)
        assert decision.accepted == 1 and decision.rejected_at is None
        assert len(decision.tokens) == 2 and decision.tokens[0] == 0
        counts[decision.tokens[1]] += 1
    assert max(abs(count / 3000 - 1/3) for count in counts) <= .045, counts
