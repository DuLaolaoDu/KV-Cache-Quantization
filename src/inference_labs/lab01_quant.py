"""学生实现：真实 FP8 存储与反量化。"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor, dtype


@dataclass(frozen=True)
class QuantizedKV:
    codes: "Tensor"
    scale: "Tensor"


def quantize(x: "Tensor", granularity: str, fp8_dtype: "dtype") -> QuantizedKV:
    """量化 [Hkv, T, D] 的一个 K 或 V。

    granularity 为 tensor 或 head，分别返回标量 float32 scale 或 [Hkv,1,1] scale。
    fp8_dtype 支持 torch.float8_e4m3fn 与 torch.float8_e5m2。
    codes 形状和设备与 x 一致，dtype 为指定 FP8 格式；scale 有限且为正。
    维度不符、不支持的粒度或格式、空张量或非有限输入抛出 ValueError。
    """
    # TODO 01：分别对 K/V 计算动态 scale，处理零张量、饱和与 FP8 舍入。
    raise NotImplementedError("实验 01：实现 FP8 量化")


def dequantize(storage: QuantizedKV, output_dtype: "dtype") -> "Tensor":
    """将 codes 和 scale 在原设备恢复为指定 dtype，不改写量化载荷；载荷或广播维度不合法抛出 ValueError。"""
    # TODO 01：验证广播维度并恢复数据。
    raise NotImplementedError("实验 01：实现反量化")
