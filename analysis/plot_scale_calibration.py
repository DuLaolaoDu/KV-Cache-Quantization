import csv
from pathlib import Path

import matplotlib.pyplot as plt

src = Path("results/lab01/member5/20261214/scale-calibration-summary.csv")
out = Path("results/lab01/member5/20261214/scale-calibration-attention.png")

rows = list(csv.DictReader(src.open(encoding="utf-8")))

fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)

for ax, layer in zip(axes, (0, 18, 35)):
    for variant, color in (("immediate", "tab:blue"), ("offline", "tab:orange")):
        selected = [
            r for r in rows
            if int(r["layer"]) == layer and r["variant"] == variant
        ]
        selected.sort(key=lambda r: int(r["length"]))

        x = [int(r["length"]) for r in selected]
        y = [float(r["attention_rel_l2"]) for r in selected]

        ax.plot(x, y, marker="o", label=variant, color=color)

    ax.axhline(0.50, color="red", linestyle="--", linewidth=1)
    ax.set_title(f"Layer {layer}")
    ax.set_xlabel("Input length")
    ax.set_xticks([512, 2048, 4096])
    ax.grid(alpha=0.3)

axes[0].set_ylabel("Attention relative L2 error")
axes[-1].legend()
fig.tight_layout()

out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=180)
print(f"wrote {out}")
