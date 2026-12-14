import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

src = Path("results/lab01/member5/20261214/scale-calibration-formal.json")
out = Path("results/lab01/member5/20261214/scale-calibration-summary.csv")

data = json.loads(src.read_text())
groups = defaultdict(list)

for row in data["rows"]:
    key = (row["layer"], row["length"], row["variant"])
    groups[key].append(row)

metrics = [
    "k_rel_l2",
    "v_rel_l2",
    "attention_rel_l2",
    "k_clip_fraction",
    "v_clip_fraction",
    "k_zero_fraction",
    "v_zero_fraction",
]

fields = [
    "layer",
    "length",
    "variant",
    "samples",
    *metrics,
    "offline_minus_immediate_attention",
]

rows = []

for layer in sorted({r["layer"] for r in data["rows"]}):
    for length in sorted({r["length"] for r in data["rows"]}):
        medians = {}

        for variant in ("immediate", "offline"):
            values = groups[(layer, length, variant)]
            medians[variant] = {
                metric: statistics.median(float(r[metric]) for r in values)
                for metric in metrics
            }

            rows.append({
                "layer": layer,
                "length": length,
                "variant": variant,
                "samples": len(values),
                **medians[variant],
                "offline_minus_immediate_attention": "",
            })

        delta = (
            medians["offline"]["attention_rel_l2"]
            - medians["immediate"]["attention_rel_l2"]
        )

        for row in rows[-2:]:
            row["offline_minus_immediate_attention"] = delta

out.parent.mkdir(parents=True, exist_ok=True)

with out.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

print(f"wrote {out}")

for variant in ("immediate", "offline"):
    values = [r for r in data["rows"] if r["variant"] == variant]
    print(
        variant,
        "max_k=", max(r["k_rel_l2"] for r in values),
        "max_v=", max(r["v_rel_l2"] for r in values),
        "max_attention=", max(r["attention_rel_l2"] for r in values),
        "max_k_clip=", max(r["k_clip_fraction"] for r in values),
        "max_v_clip=", max(r["v_clip_fraction"] for r in values),
    )

failed = [
    r for r in data["rows"]
    if r["k_rel_l2"] > 0.10
    or r["v_rel_l2"] > 0.10
    or r["attention_rel_l2"] > 0.50
]

print("failed_rows =", len(failed))
