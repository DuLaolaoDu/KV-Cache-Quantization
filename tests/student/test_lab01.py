import pytest
from inference_labs.lab01_quant import dequantize, quantize

pytestmark = pytest.mark.student
torch = pytest.importorskip("torch")


@pytest.mark.parametrize("name", ["float8_e4m3fn", "float8_e5m2"])
def test_real_fp8_storage_and_zero_head(name):
    fp8 = getattr(torch, name)
    x = torch.tensor([[[0., 0.], [0., 0.]], [[1e-4, -2e-4], [1e-4, 0.]], [[30., -60.], [30., 0.]]])
    for grain, shape in [("tensor", ()), ("head", (3, 1, 1))]:
        storage = quantize(x.clone(), grain, fp8)
        assert storage.codes.dtype == fp8 and storage.codes.element_size() == 1
        assert storage.codes.shape == x.shape
        assert storage.scale.dtype == torch.float32 and storage.scale.shape == shape
        assert (storage.scale > 0).all() and torch.isfinite(storage.scale).all()
        restored = dequantize(storage, torch.float32)
        torch.testing.assert_close(restored[0], x[0], rtol=0, atol=0)
        torch.testing.assert_close(restored[2], x[2], rtol=.2, atol=0)
        if grain == "head":
            torch.testing.assert_close(restored[1], x[1], rtol=.2, atol=0)


def test_rejects_nonfinite():
    with pytest.raises(ValueError):
        quantize(torch.full((1, 1, 1), float("inf")), "tensor", torch.float8_e4m3fn)


def test_clipped_input_is_scored_against_original_k():
    gold = torch.full((2, 4, 8), 10.0)
    for grain in ("tensor", "head"):
        storage = quantize(gold.clone(), grain, torch.float8_e4m3fn)
        actual = dequantize(storage, gold.dtype)
        error = (actual - gold).norm().item() / gold.norm().item()
        assert error <= .10, f"{grain}: 原始 K=10 的相对误差 {error:.4f}；还原成 1 的误差为 0.9"
