"""可视化验证集预测：随机 16 张，标注真值/预测，正确绿色、错误红色。"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/cifar10_subset")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--num", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_dir = root / args.data_dir
    out_dir = root / args.out_dir

    with open(out_dir / "val_predictions.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    rng = random.Random(args.seed)
    picks = rng.sample(rows, min(args.num, len(rows)))

    cols = 4
    n = len(picks)
    rows_n = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 2.6, rows_n * 2.9))
    axes = axes.flatten()

    for ax, r in zip(axes, picks):
        img = Image.open(data_dir / "val" / r["true_name"] / r["filename"]).convert("RGB")
        ax.imshow(img)
        ok = r["correct"] == "1"
        color = "#2E7D32" if ok else "#C62828"
        ax.set_title(
            f"真值: {r['true_name']}\n预测: {r['pred_name']} ({float(r['confidence']) * 100:.0f}%)",
            fontsize=9,
            color=color,
        )
        ax.axis("off")

    for ax in axes[n:]:
        ax.axis("off")

    fig.suptitle("验证集预测示例", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "predictions_grid.png", dpi=160)
    print(f"已生成 {out_dir / 'predictions_grid.png'}")


if __name__ == "__main__":
    main()