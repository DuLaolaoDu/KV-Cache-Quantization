import json
import statistics
import time

import torch

from inference_labs.inference_lab_tools import capture_qwen_qkv, load_qwen
from inference_labs.kv_cases import seeded_ids

FP8_MAX = 448.0
LAYERS = (0, 18, 35)
LENGTHS = (512, 2048, 4096)
SEEDS = (1001, 1002)


def measure(model, length, layer):
    torch.cuda.synchronize()
    started = time.perf_counter()

    k_amax = None
    v_amax = None

    for seed in SEEDS:
        _, k, v = capture_qwen_qkv(
            model,
            seeded_ids(length, seed),
            layer,
        )

        current_k = k.float().abs().amax(dim=(1, 2), keepdim=True)
        current_v = v.float().abs().amax(dim=(1, 2), keepdim=True)

        k_amax = current_k if k_amax is None else torch.maximum(k_amax, current_k)
        v_amax = current_v if v_amax is None else torch.maximum(v_amax, current_v)

        del k, v, current_k, current_v

    torch.cuda.synchronize()
    return time.perf_counter() - started
    
def measure_repeated(model, length, layer, warmup=1, repeats=3):
    for _ in range(warmup):
        measure(model, length, layer)

    values = [
        measure(model, length, layer)
        for _ in range(repeats)
    ]
    return values

model = load_qwen("/root/autodl-tmp/models/qwen3-4b")

rows = []

for layer in LAYERS:
    for length in LENGTHS:
        values = measure_repeated(model, length, layer)
        rows.append({
            "layer": layer,
            "length": length,
            "calibration_seeds": list(SEEDS),
            "warmup": 1,
            "repeats": 3,
            "seconds": values,
            "median_seconds": statistics.median(values),
            "min_seconds": min(values),
            "max_seconds": max(values),
        })
        print(rows[-1])

from pathlib import Path

output = Path(
    "results/lab01/member5/scale-calibration-time-20261214-v2.json"
)
output.parent.mkdir(parents=True, exist_ok=True)

output.write_text(
    json.dumps(rows, indent=2),
    encoding="utf-8",
)
