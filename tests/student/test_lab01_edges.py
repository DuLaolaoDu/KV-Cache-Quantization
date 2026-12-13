import pytest
from inference_labs.lab01_quant import QuantizedKV, dequantize, quantize

pytestmark = pytest.mark.student
torch = pytest.importorskip("torch")


def _rel_l2(actual: torch.Tensor, ref: torch.Tensor) -> float:
    return (actual - ref).float().norm().item() / max(ref.float().norm().item(), 1e-12)


@pytest.mark.parametrize("fp8_name", ["float8_e4m3fn", "float8_e5m2"])
def test_three_head_hand_calc_underflow_and_clipping(fp8_name):
    fp8 = getattr(torch, fp8_name)
    fp8_max = torch.finfo(fp8).max
    x = torch.tensor(
        [
            [[0.0, 0.0], [0.0, 0.0]],
            [[1e-4, -2e-4], [1e-4, 0.0]],
            [[30.0, -60.0], [30.0, 0.0]],
        ],
        dtype=torch.float32,
    )

    st_tensor = quantize(x, "tensor", fp8)
    st_head = quantize(x, "head", fp8)

    # Scale 数量与载荷字节下限
    assert st_tensor.codes.numel() * st_tensor.codes.element_size() == 12
    assert st_tensor.scale.numel() == 1 and st_tensor.scale.element_size() == 4
    assert st_head.scale.numel() == 3 and st_head.scale.element_size() == 4

    out_tensor = dequantize(st_tensor, torch.float32)
    out_head = dequantize(st_head, torch.float32)

    # 全零 Head 精确复原
    torch.testing.assert_close(out_tensor[0], x[0], rtol=0, atol=0)
    torch.testing.assert_close(out_head[0], x[0], rtol=0, atol=0)

    # 分离统计：下溢归零比例 vs 显式裁剪比例
    nonzero_mask = x != 0
    underflow_tensor = ((st_tensor.codes.float() == 0) & nonzero_mask).float().sum() / nonzero_mask.sum()
    underflow_head = ((st_head.codes.float() == 0) & nonzero_mask).float().sum() / nonzero_mask.sum()
    clipped_tensor = ((x.abs() / st_tensor.scale) > fp8_max).float().mean()
    clipped_head = ((x.abs() / st_head.scale) > fp8_max).float().mean()

    assert clipped_tensor == 0.0 and clipped_head == 0.0
    assert underflow_head == 0.0
    if fp8 == torch.float8_e4m3fn:
        assert underflow_tensor > 0.0  # Head 1 中的 1e-4 在 E4M3 per-tensor 下会下溢为 0
        assert _rel_l2(out_tensor[1], x[1]) > 0.5
    assert _rel_l2(out_head[1], x[1]) < 1e-4


@pytest.mark.parametrize("fp8_name", ["float8_e4m3fn", "float8_e5m2"])
def test_all_zero_and_tiny_nonzero_scale_floor(fp8_name):
    fp8 = getattr(torch, fp8_name)
    zeros = torch.zeros((2, 3, 4), dtype=torch.bfloat16)
    for grain in ("tensor", "head"):
        st = quantize(zeros, grain, fp8)
        assert torch.isfinite(st.scale).all() and (st.scale > 0).all()
        restored = dequantize(st, torch.bfloat16)
        torch.testing.assert_close(restored, zeros, rtol=0, atol=0)

    tiny = torch.full((2, 2, 2), 1e-40, dtype=torch.float32)
    for grain in ("tensor", "head"):
        st = quantize(tiny, grain, fp8)
        assert torch.isfinite(st.scale).all() and (st.scale >= torch.finfo(torch.float32).tiny).all()
        assert torch.isfinite(dequantize(st, torch.float32)).all()


@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_immutability_and_output_dtypes(out_dtype):
    x = torch.randn(3, 4, 8, dtype=torch.float32)
    x_orig = x.clone()
    st = quantize(x, "head", torch.float8_e4m3fn)
    codes_orig = st.codes.clone()
    scale_orig = st.scale.clone()

    restored = dequantize(st, out_dtype)
    assert restored.dtype == out_dtype and restored.shape == x.shape and restored.device == x.device
    torch.testing.assert_close(x, x_orig, rtol=0, atol=0)
    assert torch.equal(st.codes.view(torch.uint8), codes_orig.view(torch.uint8))
    torch.testing.assert_close(st.scale, scale_orig, rtol=0, atol=0)


def test_quantize_invalid_inputs():
    valid = torch.ones((2, 3, 4), dtype=torch.float32)
    with pytest.raises(ValueError):
        quantize("not_a_tensor", "tensor", torch.float8_e4m3fn)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        quantize(valid, "channel", torch.float8_e4m3fn)
    with pytest.raises(ValueError):
        quantize(valid, "tensor", torch.float16)
    with pytest.raises(ValueError):
        quantize(torch.ones((3, 4)), "tensor", torch.float8_e4m3fn)
    with pytest.raises(ValueError):
        quantize(torch.empty((2, 0, 4)), "head", torch.float8_e4m3fn)
    with pytest.raises(ValueError):
        quantize(torch.ones((2, 3, 4), dtype=torch.int32), "tensor", torch.float8_e4m3fn)
    with pytest.raises(ValueError):
        quantize(valid.to(torch.float8_e4m3fn), "tensor", torch.float8_e4m3fn)
    bad_nan = valid.clone()
    bad_nan[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        quantize(bad_nan, "head", torch.float8_e4m3fn)
    bad_ninf = valid.clone()
    bad_ninf[1, 2, 3] = float("-inf")
    with pytest.raises(ValueError):
        quantize(bad_ninf, "tensor", torch.float8_e5m2)


def test_dequantize_invalid_inputs():
    codes = torch.zeros((3, 2, 4), dtype=torch.float8_e4m3fn)
    good_scale = torch.ones((3, 1, 1), dtype=torch.float32)

    with pytest.raises(ValueError):
        dequantize((codes, good_scale), torch.float32)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        dequantize(QuantizedKV(codes=torch.zeros((3, 2, 4)), scale=good_scale), torch.float32)
    with pytest.raises(ValueError):
        dequantize(QuantizedKV(codes=codes, scale=good_scale.to(torch.float16)), torch.float32)
    with pytest.raises(ValueError):
        dequantize(QuantizedKV(codes=codes, scale=torch.ones((3,), dtype=torch.float32)), torch.float32)
    with pytest.raises(ValueError):
        dequantize(QuantizedKV(codes=codes, scale=torch.ones((2, 1, 1), dtype=torch.float32)), torch.float32)
    with pytest.raises(ValueError):
        dequantize(QuantizedKV(codes=codes, scale=torch.zeros((3, 1, 1), dtype=torch.float32)), torch.float32)
    with pytest.raises(ValueError):
        dequantize(QuantizedKV(codes=codes, scale=torch.full((3, 1, 1), -1.0, dtype=torch.float32)), torch.float32)
    with pytest.raises(ValueError):
        dequantize(QuantizedKV(codes=codes, scale=torch.full((3, 1, 1), float("inf"), dtype=torch.float32)), torch.float32)
    with pytest.raises(ValueError):
        dequantize(QuantizedKV(codes=codes, scale=good_scale), torch.int8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 CUDA 设备")
def test_cuda_device_consistency():
    x = torch.randn(4, 8, 16, device="cuda", dtype=torch.bfloat16)
    for grain in ("tensor", "head"):
        st = quantize(x, grain, torch.float8_e4m3fn)
        assert st.codes.device.type == "cuda"
        assert st.scale.device.type == "cuda"
        out = dequantize(st, torch.bfloat16)
        assert out.device.type == "cuda" and out.dtype == torch.bfloat16

    with pytest.raises(ValueError):
        dequantize(QuantizedKV(codes=st.codes, scale=st.scale.cpu()), torch.bfloat16)
