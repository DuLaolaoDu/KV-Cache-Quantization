"""Run from repository root with python analysis/member6_compare.py."""

import csv
import hashlib
import json
import math
import tarfile
from pathlib import Path
from statistics import median

import zipfile
import re
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("results/lab01")
archive = Path("member6-reproduction-20261214.tar.gz")
original = next((root / "member3/20261213/raw").glob("*18-35*/result.json"))

if (
    hashlib.sha256(archive.read_bytes()).hexdigest()
    != "dd8557bfac887fb0bec9b90c6b56d591f816cf0d4bbfc765f28e3590ef68a46c"
):
    raise ValueError("Unexpected member6 archive")
with tarfile.open(archive) as package:
    rerun = json.load(
        package.extractfile("member6/layer35-20261214-165951/result.json")
    )


def summarize(data, layer=35):
    cases = [c for c in data["cases"] if c["layer"] == layer]
    expected = {
        f"{n}-layer-{layer}-{v}"
        for n in (512, 2048, 4096)
        for v in ("bf16", "tensor", "head")
    }
    if (
        data["status"] != "completed"
        or len(cases) != 9
        or {c["id"] for c in cases} != expected
    ):
        raise ValueError("Incomplete layer matrix")
    rows = {}
    for c in cases:
        base = c["variant"] == "bf16"
        stages = (
            ["attention"]
            if base
            else ["encode", "decode", "cached_bf16_attention", "decode_then_attention"]
        )
        if not base:
            for key, limit in data["fp8_rel_l2_limits"].items():
                norms = c["error_norms"][key]
                value = norms["diff_norm"] / max(norms["reference_norm"], 1e-12)
                if not c["correct"] or not math.isclose(value, c[key]) or value > limit:
                    raise ValueError((c["id"], key))
        for stage in stages:
            samples = c[stage]
            if sorted(s["repeat"] for s in samples) != [1, 2, 3]:
                raise ValueError((c["id"], stage))
            for s in samples:
                if (
                    not all(
                        math.isfinite(s[k]) and s[k] > 0 for k in ("cuda_ms", "wall_ms")
                    )
                    or not 0 <= s["allocated_before_bytes"] <= s["peak_allocated_bytes"]
                ):
                    raise ValueError((c["id"], stage, s["repeat"]))
            rows[c["id"], stage] = dict(
                stored_bytes=c["stored_bytes"],
                peak_allocated_bytes=median(s["peak_allocated_bytes"] for s in samples),
                allocated_before_bytes=median(
                    s["allocated_before_bytes"] for s in samples
                ),
                **{k: c.get(k) for k in data["fp8_rel_l2_limits"]},
                cuda_ms=median(s["cuda_ms"] for s in samples),
                wall_ms=median(s["wall_ms"] for s in samples),
                extra_peak_bytes=median(
                    s["peak_allocated_bytes"] - s["allocated_before_bytes"]
                    for s in samples
                ),
            )
    return rows


old = summarize(json.loads(original.read_text(encoding="utf8")))
new = summarize(rerun)
out = root / "member6/20261214/layer35.csv"
out.parent.mkdir(parents=True, exist_ok=True)
with out.open("w", newline="", encoding="utf8") as f:
    writer = csv.writer(f)
    writer.writerow(["case_id", "stage", "metric", "member3", "member6", "change_pct"])
    for (case, stage), row in new.items():
        for key, val in row.items():
            before = old[case, stage][key]
            if val is not None:
                writer.writerow(
                    [
                        case,
                        stage,
                        key,
                        before,
                        val,
                        (val / before - 1) * 100 if before else "",
                    ]
                )
                if val != before and key not in (
                    "cuda_ms",
                    "wall_ms",
                    "extra_peak_bytes",
                    "peak_allocated_bytes",
                    "allocated_before_bytes",
                ):
                    raise ValueError(("Reproduction mismatch", case, key))
        if stage in ("attention", "decode_then_attention"):
            base = case.rsplit("-", 1)[0] + "-bf16"
            print(
                case,
                *[
                    round(d[case, stage][k] / d[base, "attention"][k], 3)
                    for k in ("cuda_ms", "wall_ms")
                    for d in (old, new)
                ],
                round(100 * (row["cuda_ms"] / old[case, stage]["cuda_ms"] - 1), 2),
            )


# Full local matrix, HTTP requests and scale experiments have separate units.
def save(name, rows):
    with (out.parent / (name + ".csv")).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


local, reads = [], []
for layer in (0, 18, 35):
    path = (
        original if layer else next(original.parent.parent.glob("*layer0*/result.json"))
    )
    matrix = summarize(json.loads(path.read_bytes()), layer)
    for (case, stage), row in matrix.items():
        local.append(dict(source=path.as_posix(), case_id=case, stage=stage, **row))
        if stage == "decode_then_attention":
            baseline = matrix[case.rsplit("-", 1)[0] + "-bf16", "attention"]
            reads.append(
                dict(
                    case_id=case,
                    saving_pct=100
                    * (1 - row["stored_bytes"] / baseline["stored_bytes"]),
                    cuda_ratio=row["cuda_ms"] / baseline["cuda_ms"],
                    wall_ratio=row["wall_ms"] / baseline["wall_ms"],
                    **row,
                )
            )
save("local_stages", local)
save("reads", reads)

service = root / "member4/20261214"
http, prompts = [], {}
for mode in ("bf16", "fp8"):
    log = next((service / "logs").glob(f"*-{mode}-*.log"))
    capacity = int(
        re.search(r"GPU KV cache size: ([\d,]+)", log.read_text(encoding="utf8"))
        .group(1)
        .replace(",", "")
    )
    path = next((service / "results").rglob(f"*-{mode}-*.json"))
    d = json.loads(path.read_bytes())
    if d["status"] != "completed":
        raise ValueError(path)
    for c in d["cases"]:
        samples = c["samples"]
        if sorted(s["repeat"] for s in samples) != [1, 2, 3]:
            raise ValueError(c["id"])
        times = []
        for sample in samples:
            q = sample["request"]
            n = q["input_tokens"]
            ids = q["prompt_token_ids"]
            if (
                prompts.setdefault(n, ids) != ids
                or len(ids) != n
                or len(q["output_ids"]) != 64
            ):
                raise ValueError(c["id"])
            t = (q["last_packet_ms"] - q["first_packet_ms"]) / (
                len(q["output_ids"]) - q["first_batch_tokens"]
            )
            if (
                not math.isclose(t, q["tpot_ms"])
                or q["first_packet_ms"] != q["ttft_ms"]
            ):
                raise ValueError(c["id"])
            times.append(t)
        http.append(
            dict(
                mode=mode,
                length=n,
                capacity_tokens=capacity,
                ttft_ms=median(s["request"]["first_packet_ms"] for s in samples),
                tpot_ms=median(times),
                source=path.as_posix(),
            )
        )
http.sort(key=lambda row: (row["mode"], row["length"]))
if [(r["mode"], r["length"]) for r in http] != [
    (m, n) for m in ("bf16", "fp8") for n in (512, 2048, 4096)
]:
    raise ValueError("Incomplete HTTP matrix")
save("http", http)
print(http)


snapshot = out.parent / "member5-d9297fa.zip"
if (
    hashlib.sha256(snapshot.read_bytes()).hexdigest()
    != "0ce05d619101325d714d1c06284fa7b4e2d9e4cb73b23e704999e34992beea1f"
):
    raise ValueError("Unexpected member5 snapshot")


def load_scale(name):
    with zipfile.ZipFile(snapshot) as bundle:
        return json.loads(bundle.read(f"scale-calibration-{name}.json"))


scales = []
for study in ("formal", "cross-length"):
    d = load_scale(study)
    groups = {}
    for r in d["rows"]:
        n = r.get("length", r.get("test_length"))
        groups.setdefault((n, r["layer"], r["variant"]), []).append(r)
    if len(groups) != 18 or set(d["test_seeds"]) & set(d["calibration_seeds"]):
        raise ValueError(study)
    for (n, layer_id, v), group in sorted(groups.items()):
        if sorted(r["test_seed"] for r in group) != sorted(d["test_seeds"]):
            raise ValueError(group)
        metrics = {
            k: median(r[k] for r in group)
            for k in group[0]
            if k.endswith(("_fraction", "_bytes", "_rel_l2"))
        }
        for k in group[0]:
            # Both decode()[0] and decode()[1] compute K and V together.
            if k.endswith("_cuda_ms") and k not in {
                "decode_k_cuda_ms",
                "decode_v_cuda_ms",
            }:
                metrics[k] = median(median(r[k]) for r in group)
        scales.append(dict(study=study, length=n, layer=layer_id, variant=v, **metrics))
save("scales", scales)
save(
    "calibration_time",
    [
        dict(layer=r["layer"], length=r["length"], seconds=median(r["seconds"]))
        for r in load_scale("time")
    ],
)
for key in ("cuda_ratio", "wall_ratio", "saving_pct", "attention_rel_l2"):
    print(key, min(r[key] for r in reads), max(r[key] for r in reads))
for r in scales:
    if r["variant"] != "immediate":
        print(
            r["variant"],
            r["length"],
            r["layer"],
            round(r["attention_rel_l2"], 5),
            r["k_clip_fraction"],
        )

fonts = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
font = next(
    (
        f
        for f in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "SimHei")
        if f in fonts
    ),
    None,
)


def label(zh, en):
    return zh if font else en


plt.rcParams.update(
    {
        "font.family": font or "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#cbd5df",
        "text.color": "#152d46",
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 13,
    }
)
fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
colors = ["#167b80", "#cc5c35", "#5366ae"]
labels = [f"{n}\nL{layer_id}" for layer_id in (0, 18, 35) for n in (512, 2048, 4096)]
for ax in axes.flat:
    ax.grid(axis="y", color="#e1e7ee")
    ax.set_axisbelow(True)
for ax, key, title in zip(
    axes[0],
    ["cuda_ratio", "attention_rel_l2"],
    [
        label("本地读取耗时 / BF16 耗时（CUDA）", "CUDA read time / BF16"),
        label("本地 Attention 相对 L2 误差", "Attention relative L2"),
    ],
):
    for i, v in enumerate(["tensor", "head"]):
        values = [
            next(r[key] for r in reads if r["case_id"] == f"{n}-layer-{layer_id}-{v}")
            for layer_id in (0, 18, 35)
            for n in (512, 2048, 4096)
        ]
        ax.bar(
            [x + 0.36 * (i - 0.5) for x in range(9)],
            values,
            0.34,
            color=colors[i],
            label="per-" + v,
        )
    ax.set_xticks(range(9), labels)
    ax.set_title(title)
    ax.set_ylim(0, max(b.get_height() for b in ax.patches) * 1.22)
    ax.legend(ncols=2, frameon=False, loc="upper right")
axes[0, 0].axhline(1, ls="--", color="#34465c")
ax = axes[1, 0]
for i, k in enumerate(["ttft_ms", "tpot_ms"]):
    changes = [100 * (b[k] / a[k] - 1) for a, b in zip(http[:3], http[3:])]
    bars = ax.bar(
        [x + 0.34 * (i - 0.5) for x in range(3)],
        changes,
        0.32,
        color=colors[i],
        label=["TTFT", "TPOT"][i],
    )
    ax.bar_label(bars, fmt="%.2f%%", padding=3)
ax.set_xticks(range(3), [str(r["length"]) for r in http[:3]])
ax.set_ylim(-5.5, 12.5)
ax.axhline(0, color="#34465c")
ax.set_title(label("HTTP 服务时延变化（FP8 相对 BF16）", "HTTP latency change vs BF16"))
ax.legend(frameon=False)
ax = axes[1, 1]
for i, v in enumerate(["immediate", "offline", "offline_512"]):
    vals = [
        next(
            r["attention_rel_l2"]
            for r in scales
            if r["variant"] == v and r["layer"] == 35 and r["length"] == n
        )
        for n in (512, 2048, 4096)
    ]
    ax.bar(
        [x + 0.26 * (i - 1) for x in range(3)],
        vals,
        0.25,
        color=colors[i],
        label=[
            label("即时", "Immediate"),
            label("同长度校准", "Matched"),
            label("512 校准", "512 calibration"),
        ][i],
    )
ax.set_xticks(range(3), ["512", "2048", "4096"])
ax.set_ylim(0, 0.085)
ax.set_title(
    label(
        "第 35 层校准实验 · Attention 相对 L2 误差",
        "Layer 35 calibration | Attention relative L2",
    )
)
ax.legend(ncols=3, frameon=False)
for ax in axes[1]:
    ax.set_xlabel(label("输入长度（Token）", "Input length (tokens)"))
fig.suptitle(
    label(
        "上排按输入 Token 数和层分组。时延取 3 轮中位数，校准误差取 3 个测试种子的中位数。",
        "Top row: tokens and layer. Latency: median of 3 runs. Calibration error: median of 3 seeds.",
    ),
    fontsize=11,
)
fig.savefig(out.parent / "overview.png", dpi=165)
plt.close(fig)
# One layer, one baseline per length. Storage includes scale metadata.
fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
for i, v in enumerate(("bf16", "tensor", "head")):
    for ax, key in zip(axes, ("stored_bytes", "wall_ms")):
        values = []
        for n in (512, 2048, 4096):
            stage = "attention" if v == "bf16" else "decode_then_attention"
            r = next(
                r
                for r in local
                if r["case_id"] == f"{n}-layer-35-{v}" and r["stage"] == stage
            )
            values.append(r[key] / (2**20 if key == "stored_bytes" else 1))
        ax.bar(
            [x + 0.26 * (i - 1) for x in range(3)],
            values,
            0.25,
            color=colors[i],
            label=["BF16", "per-tensor", "per-head"][i],
        )
for ax, title in zip(
    axes, ["KV storage incl. scales (MiB)", "Read time (wall ms, median of 3 runs)"]
):
    ax.set_title(title)
    ax.set_xticks(range(3), ["512", "2048", "4096"])
    ax.set_xlabel("Layer 35 / input tokens")
    ax.set_ylim(0, max(b.get_height() for b in ax.patches) * 1.25)
    ax.legend(ncols=3, frameon=False, loc="upper left")
fig.savefig(out.parent / "storage.png", dpi=150)
plt.close(fig)
