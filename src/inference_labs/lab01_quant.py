"""学生实现：真实 FP8 存储与反量化。"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor, dtype


@dataclass(frozen=True)
class QuantizedKV:
    codes: "Tensor"
    scale: "Tensor"


def _fp8_max(fp8_dtype: "dtype") -> float:
    import torch

    if fp8_dtype == torch.float8_e4m3fn:
        return 448.0
    if fp8_dtype == torch.float8_e5m2:
        return 57344.0
    raise ValueError("不支持的 FP8 格式")


def quantize(x: "Tensor", granularity: str, fp8_dtype: "dtype") -> QuantizedKV:
    """量化 [Hkv, T, D] 的一个 K 或 V。

    granularity 为 tensor 或 head，分别返回标量 float32 scale 或 [Hkv,1,1] scale。
    fp8_dtype 支持 torch.float8_e4m3fn 与 torch.float8_e5m2。
    codes 形状和设备与 x 一致，dtype 为指定 FP8 格式；scale 有限且为正。
    维度不符、不支持的粒度或格式、空张量或非有限输入抛出 ValueError。
    """
    import torch

    if not isinstance(x, torch.Tensor):
        raise ValueError("x 必须是 torch.Tensor")
    fp8_max = _fp8_max(fp8_dtype)
    if granularity not in ("tensor", "head"):
        raise ValueError("granularity 必须是 tensor 或 head")
    if x.ndim != 3 or any(size == 0 for size in x.shape):
        raise ValueError("x 必须是非空三维张量 [Hkv, T, D]")
    if not x.is_floating_point() or x.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise ValueError("x 必须是非 FP8 的浮点张量")
    if not torch.isfinite(x).all():
        raise ValueError("x 不能包含 NaN 或无穷大")

    values = x.float()
    if granularity == "tensor":
        amax = values.abs().amax()
    else:
        amax = values.abs().amax(dim=(1, 2), keepdim=True)
    scale = torch.where(amax > 0, amax / fp8_max, torch.ones_like(amax)).to(torch.float32)
    scale = scale.clamp_min(torch.finfo(torch.float32).tiny)
    codes = (values / scale).clamp(-fp8_max, fp8_max).to(fp8_dtype)
    return QuantizedKV(codes=codes, scale=scale)


def dequantize(storage: QuantizedKV, output_dtype: "dtype") -> "Tensor":
    """将 codes 和 scale 在原设备恢复为指定 dtype，不改写量化载荷；载荷或广播维度不合法抛出 ValueError。"""
    import torch

    if not isinstance(storage, QuantizedKV):
        raise ValueError("storage 必须是 QuantizedKV")
    codes, scale = storage.codes, storage.scale
    if not isinstance(codes, torch.Tensor) or not isinstance(scale, torch.Tensor):
        raise ValueError("codes 和 scale 必须是张量")
    if codes.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise ValueError("codes 必须是支持的 FP8 格式")
    if codes.ndim != 3 or any(size == 0 for size in codes.shape):
        raise ValueError("codes 必须是非空三维张量")
    if scale.dtype != torch.float32:
        raise ValueError("scale 必须是 float32")
    if codes.device != scale.device:
        raise ValueError("codes 与 scale 必须在同一设备")
    if scale.ndim != 0 and tuple(scale.shape) != (codes.shape[0], 1, 1):
        raise ValueError("scale 形状必须是 () 或 [Hkv, 1, 1]")
    if not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("scale 必须有限且为正")
    if output_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("output_dtype 必须是浮点 dtype")

    return (codes.to(torch.float32) * scale).to(output_dtype)
