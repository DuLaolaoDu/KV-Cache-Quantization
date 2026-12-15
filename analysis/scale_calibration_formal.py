import argparse
import json
import subprocess
from pathlib import Path

import torch

from inference_labs.inference_lab_tools import capture_qwen_qkv, load_qwen
from inference_labs.kv_cases import sdpa, seeded_ids
from inference_labs.lab01_quant import dequantize, quantize


FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
LAYERS = (0, 18, 35)
LENGTHS = (512, 2048, 4096)
CALIBRATION_SEEDS = (1001, 1002)
TEST_SEEDS = (2001, 2002, 2003)
QUERIES = 4


def rel_l2(actual, reference):
    diff = (actual.float() - reference.float()).norm().item()
    norm = reference.float().norm().item()
    return diff / max(norm, 1e-12)


def fixed_scale(x):
    amax = x.float().abs().amax(dim=(1, 2), keepdim=True)
    return torch.where(
        amax > 0,
        amax / FP8_MAX,
        torch.ones_like(amax),
    ).to(torch.float32).clamp_min(torch.finfo(torch.float32).tiny)


def fixed_quantize(x, scale):
    values = x.float()
    bound = scale * FP8_MAX
    clipped = values.abs() > bound
    codes = (values / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return codes, clipped


def timed(fn, warmup=3, repeats=3):
    for _ in range(warmup):
        value = fn()
        del value
    torch.cuda.synchronize()

    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        value = fn()
        stop.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(stop))
        del value
    return samples


def capture(model, length, seed, layer):
    ids = seeded_ids(length, seed)
    q, k, v = capture_qwen_qkv(model, ids, layer)
    return q[:, -QUERIES:], k, v


def make_offline_scales(model, length, layer):
    k_amax = None
    v_amax = None

    for seed in CALIBRATION_SEEDS:
        _, k, v = capture(model, length, seed, layer)
        current_k = k.float().abs().amax(dim=(1, 2), keepdim=True)
        current_v = v.float().abs().amax(dim=(1, 2), keepdim=True)

        k_amax = current_k if k_amax is None else torch.maximum(k_amax, current_k)
        v_amax = current_v if v_amax is None else torch.maximum(v_amax, current_v)

        del k, v, current_k, current_v

    return (
        (k_amax / FP8_MAX).float().clamp_min(torch.finfo(torch.float32).tiny),
        (v_amax / FP8_MAX).float().clamp_min(torch.finfo(torch.float32).tiny),
    )


def evaluate_variant(q, k, v, reference, variant, k_scale=None, v_scale=None):
    if variant == "immediate":
        k_payload = quantize(k.clone(), "head", FP8)
        v_payload = quantize(v.clone(), "head", FP8)
        fixed_k_scale = k_payload.scale
        fixed_v_scale = v_payload.scale

        def encode_k():
            return quantize(k.clone(), "head", FP8)

        def encode_v():
            return quantize(v.clone(), "head", FP8)

        def decode():
            return (
                dequantize(k_payload, k.dtype),
                dequantize(v_payload, v.dtype),
            )

        clip_k = (k.abs() > fixed_k_scale * FP8_MAX).float().mean().item()
        clip_v = (v.abs() > fixed_v_scale * FP8_MAX).float().mean().item()
        zero_k = (k_payload.codes == 0).float().mean().item()
        zero_v = (v_payload.codes == 0).float().mean().item()
        scale_k, scale_v = fixed_k_scale, fixed_v_scale
        code_k_bytes = k_payload.codes.numel() * k_payload.codes.element_size()
        code_v_bytes = v_payload.codes.numel() * v_payload.codes.element_size()

    else:
        assert k_scale is not None and v_scale is not None
        k_codes, k_clip = fixed_quantize(k, k_scale)
        v_codes, v_clip = fixed_quantize(v, v_scale)

        def encode_k():
            return fixed_quantize(k, k_scale)[0]

        def encode_v():
            return fixed_quantize(v, v_scale)[0]

        def decode():
            return (
                (k_codes.float() * k_scale).to(k.dtype),
                (v_codes.float() * v_scale).to(v.dtype),
            )

        clip_k = k_clip.float().mean().item()
        clip_v = v_clip.float().mean().item()
        zero_k = (k_codes == 0).float().mean().item()
        zero_v = (v_codes == 0).float().mean().item()
        scale_k, scale_v = k_scale, v_scale
        code_k_bytes = k_codes.numel() * k_codes.element_size()
        code_v_bytes = v_codes.numel() * v_codes.element_size()

    encode_ms_k = timed(encode_k)
    encode_ms_v = timed(encode_v)
    decode_ms_k = timed(lambda: decode()[0])
    decode_ms_v = timed(lambda: decode()[1])

    restored_k, restored_v = decode()
    attention = sdpa(q, restored_k, restored_v)

    decode_attention_ms = timed(
        lambda: sdpa(q, *decode())
    )

    return {
        "variant": variant,
        "k_rel_l2": rel_l2(restored_k, k),
        "v_rel_l2": rel_l2(restored_v, v),
        "attention_rel_l2": rel_l2(attention, reference),
        "k_clip_fraction": clip_k,
        "v_clip_fraction": clip_v,
        "k_zero_fraction": zero_k,
        "v_zero_fraction": zero_v,
        "k_scale_bytes": scale_k.numel() * scale_k.element_size(),
        "v_scale_bytes": scale_v.numel() * scale_v.element_size(),
        "k_code_bytes": code_k_bytes,
        "v_code_bytes": code_v_bytes,
        "stored_bytes": (
            code_k_bytes
            + code_v_bytes
            + scale_k.numel() * scale_k.element_size()
            + scale_v.numel() * scale_v.element_size()
        ),
        "encode_k_cuda_ms": encode_ms_k,
        "encode_v_cuda_ms": encode_ms_v,
        "decode_k_cuda_ms": decode_ms_k,
        "decode_v_cuda_ms": decode_ms_v,
        "decode_then_attention_cuda_ms": decode_attention_ms,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/root/autodl-tmp/models/qwen3-4b")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {output}")

    model = load_qwen(args.model)

    rows = []

    for layer in LAYERS:
        for length in LENGTHS:
            k_scale, v_scale = make_offline_scales(model, length, layer)

            for seed in TEST_SEEDS:
                q, k, v = capture(model, length, seed, layer)
                reference = sdpa(q, k, v)

                for variant in ("immediate", "offline"):
                    result = evaluate_variant(
                        q,
                        k,
                        v,
                        reference,
                        variant,
                        k_scale=k_scale,
                        v_scale=v_scale,
                    )
                    result.update(
                        layer=layer,
                        length=length,
                        test_seed=seed,
                        calibration_seeds=list(CALIBRATION_SEEDS),
                        fp8="float8_e4m3fn",
                        granularity="head",
                    )
                    rows.append(result)

                del q, k, v, reference

    result = {
        "schema_version": 1,
        "experiment": "lab01-scale-calibration-formal",
        "model": args.model,
        "model_revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "layers": list(LAYERS),
        "lengths": list(LENGTHS),
        "calibration_seeds": list(CALIBRATION_SEEDS),
        "test_seeds": list(TEST_SEEDS),
        "queries": QUERIES,
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
        },
        "rows": rows,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
