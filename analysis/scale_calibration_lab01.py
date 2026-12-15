import json
from pathlib import Path
from time import perf_counter

import torch

from inference_labs.inference_lab_tools import capture_qwen_qkv, load_qwen
from inference_labs.kv_cases import sdpa, seeded_ids


FP8_MAX = 448.0
LAYER = 35
LENGTH = 512
QUERIES = 4
CALIBRATION_SEEDS = (1001, 1002)
TEST_SEED = 2001


def rel_l2(actual, reference):
    diff = (actual.float() - reference.float()).norm().item()
    norm = reference.float().norm().item()
    return diff / max(norm, 1e-12)


def per_head_scale(x):
    amax = x.float().abs().amax(dim=(1, 2), keepdim=True)
    scale = torch.where(
        amax > 0,
        amax / FP8_MAX,
        torch.ones_like(amax),
    )
    return scale.to(torch.float32).clamp_min(torch.finfo(torch.float32).tiny)


def fixed_quant_dequant(x, scale):
    values = x.float()
    bound = scale * FP8_MAX
    clipped = values.abs() > bound
    codes = (values / scale).clamp(-FP8_MAX, FP8_MAX).to(
        torch.float8_e4m3fn
    )
    restored = (codes.float() * scale).to(x.dtype)

    return {
        "restored": restored,
        "clip_fraction": clipped.float().mean().item(),
        "zero_fraction": (codes == 0).float().mean().item(),
        "scale_bytes": scale.numel() * scale.element_size(),
        "code_bytes": codes.numel() * codes.element_size(),
    }


def timed_cuda(fn):
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    result = fn()
    stop.record()
    torch.cuda.synchronize()
    return result, start.elapsed_time(stop)


def capture(model, seed):
    ids = seeded_ids(LENGTH, seed)
    q, k, v = capture_qwen_qkv(model, ids, LAYER)
    return q[:, -QUERIES:], k, v


def main():
    model_path = "/root/autodl-tmp/models/qwen3-4b"
    model = load_qwen(model_path)

    calibration = [capture(model, seed) for seed in CALIBRATION_SEEDS]
    q_test, k_test, v_test = capture(model, TEST_SEED)

    q_reference = sdpa(q_test, k_test, v_test)

    offline_k_amax = torch.stack(
        [k.float().abs().amax(dim=(1, 2)) for _, k, _ in calibration]
    ).amax(dim=0).view(-1, 1, 1)

    offline_v_amax = torch.stack(
        [v.float().abs().amax(dim=(1, 2)) for _, _, v in calibration]
    ).amax(dim=0).view(-1, 1, 1)

    offline_k_scale = (offline_k_amax / FP8_MAX).to(torch.float32)
    offline_v_scale = (offline_v_amax / FP8_MAX).to(torch.float32)

    rows = []

    for name, k_scale, v_scale in [
        ("immediate", per_head_scale(k_test), per_head_scale(v_test)),
        ("offline", offline_k_scale, offline_v_scale),
    ]:
        started = perf_counter()

        k_result, k_encode_ms = timed_cuda(
            lambda: fixed_quant_dequant(k_test, k_scale)
        )
        v_result, v_encode_ms = timed_cuda(
            lambda: fixed_quant_dequant(v_test, v_scale)
        )

        k_restored = k_result["restored"]
        v_restored = v_result["restored"]

        _, attention_ms = timed_cuda(
            lambda: sdpa(q_test, k_restored, v_restored)
        )
        attention = sdpa(q_test, k_restored, v_restored)

        rows.append(
            {
                "variant": name,
                "layer": LAYER,
                "length": LENGTH,
                "calibration_seeds": list(CALIBRATION_SEEDS),
                "test_seed": TEST_SEED,
                "k_rel_l2": rel_l2(k_restored, k_test),
                "v_rel_l2": rel_l2(v_restored, v_test),
                "attention_rel_l2": rel_l2(attention, q_reference),
                "k_clip_fraction": k_result["clip_fraction"],
                "v_clip_fraction": v_result["clip_fraction"],
                "k_zero_fraction": k_result["zero_fraction"],
                "v_zero_fraction": v_result["zero_fraction"],
                "k_scale_bytes": k_result["scale_bytes"],
                "v_scale_bytes": v_result["scale_bytes"],
                "k_code_bytes": k_result["code_bytes"],
                "v_code_bytes": v_result["code_bytes"],
                "encode_k_cuda_ms": k_encode_ms,
                "encode_v_cuda_ms": v_encode_ms,
                "attention_cuda_ms": attention_ms,
                "wall_s": perf_counter() - started,
            }
        )

    output = {
        "schema_version": 1,
        "experiment": "lab01-scale-calibration-minimal",
        "model": model_path,
        "model_revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "layer": LAYER,
        "length": LENGTH,
        "queries": QUERIES,
        "fp8": "float8_e4m3fn",
        "granularity": "head",
        "calibration_seeds": list(CALIBRATION_SEEDS),
        "test_seed": TEST_SEED,
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
        },
        "rows": rows,
    }

    out = Path("results/lab01/member5/scale-calibration-minimal.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
