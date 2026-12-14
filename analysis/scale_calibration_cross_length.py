import argparse
import json
import subprocess
from pathlib import Path

import torch

from inference_labs.inference_lab_tools import load_qwen
from scale_calibration_formal import (
    CALIBRATION_SEEDS,
    FP8,
    LAYERS,
    QUERIES,
    TEST_SEEDS,
    capture,
    evaluate_variant,
    make_offline_scales,
)


CALIBRATION_LENGTH = 512
TEST_LENGTHS = (512, 2048, 4096)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="/root/autodl-tmp/models/qwen3-4b",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {output}")

    model = load_qwen(args.model)
    rows = []

    for layer in LAYERS:
        k_scale, v_scale = make_offline_scales(
            model,
            CALIBRATION_LENGTH,
            layer,
        )

        for length in TEST_LENGTHS:
            for seed in TEST_SEEDS:
                q, k, v = capture(model, length, seed, layer)
                reference = __import__(
                    "inference_labs.kv_cases",
                    fromlist=["sdpa"],
                ).sdpa(q, k, v)

                for variant in ("immediate", "offline_512"):
                    if variant == "offline_512":
                        result = evaluate_variant(
                            q,
                            k,
                            v,
                            reference,
                            "offline",
                            k_scale=k_scale,
                            v_scale=v_scale,
                        )
                    else:
                        result = evaluate_variant(
                            q,
                            k,
                            v,
                            reference,
                            "immediate",
                        )

                    result.update(
                        calibration_length=CALIBRATION_LENGTH,
                        test_length=length,
                        layer=layer,
                        test_seed=seed,
                        calibration_seeds=list(CALIBRATION_SEEDS),
                        fp8="float8_e4m3fn",
                        granularity="head",
                        variant=variant,
                    )
                    rows.append(result)

                del q, k, v, reference

    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "experiment": "lab01-scale-calibration-cross-length",
        "model": args.model,
        "model_revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "calibration_length": CALIBRATION_LENGTH,
        "test_lengths": list(TEST_LENGTHS),
        "calibration_seeds": list(CALIBRATION_SEEDS),
        "test_seeds": list(TEST_SEEDS),
        "layers": list(LAYERS),
        "queries": QUERIES,
        "fp8": str(FP8),
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
        },
        "rows": rows,
    }

    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
