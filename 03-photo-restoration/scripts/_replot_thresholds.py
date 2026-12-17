"""从阈值扫描 CSV 重画曲线（英文标签，避免 DejaVu Sans 缺中文字形）。"""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[1] / "eval/results/crack/thresholds"
SWEEPS = [("sym_point", 0.50), ("pass_min", 0.55), ("min_sym", 0.72), ("min_run", 0.15)]

fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
for ax, (label, default) in zip(axes.ravel(), SWEEPS):
    rows = list(csv.DictReader(open(OUT / f"sweep_{label}.csv", encoding="utf-8")))
    xs = [float(r["value"]) for r in rows]
    ax.plot(xs, [float(r["pos_hit_rate"]) for r in rows], "o-", color="#1f77b4",
            label="pos image hit rate (>=1 cand; recall upper bound)")
    ax.plot(xs, [float(r["neg_fp_img_rate"]) for r in rows], "s--", color="#d62728",
            label="neg image false-alarm rate")
    ax.axvline(default, color="#888888", lw=1, ls=":")
    ax.set_xlabel(label)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    ax2 = ax.twinx()
    ax2.plot(xs, [float(r["neg_fp_pix_max_pct"]) for r in rows], "^:", color="#2ca02c")
    ax2.set_ylabel("neg_fp_pix_max (%)", fontsize=8, color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c", labelsize=7)
    ax.set_title(f"{label} (default {default})", fontsize=10)
fig.suptitle("Crack candidate threshold sensitivity (max_side=480, 16 pos / 11 neg)", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "threshold_sensitivity.png", dpi=130)
print("replotted", OUT / "threshold_sensitivity.png")