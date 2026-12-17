"""高置信度错例挖掘：按置信度排序查看验证集错误，检查是否为标注噪声。

产物：
    outputs/<prefix>high_confidence_errors.csv   全部错误（按置信度降序）
    outputs/<prefix>error_grid.png               置信度最高的 Top-N 错例
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="outputs_v2/val_predictions.csv")
    parser.add_argument("--data-dir", default="data/cifar10_subset")
    parser.add_argument("--out-dir", default="outputs_v2")
    parser.add_argument("--split", default="val")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    rows = list(csv.DictReader(open(root / args.predictions, encoding="utf-8-sig")))
    errors = [r for r in rows if r["correct"] == "0"]
    errors.sort(key=lambda r: float(r["confidence"]), reverse=True)

    n = len(rows)
    print(f"错误 {len(errors)}/{n}（错误率 {len(errors) / n * 100:.2f}%）")
    for thr in (0.99, 0.95, 0.9, 0.8):
        c = sum(1 for r in errors if float(r["confidence"]) >= thr)
        print(f"  置信度 ≥ {thr:.2f} 的错例: {c}")

    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{args.prefix}high_confidence_errors.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(errors)

    picks = errors[: args.top]
    cols = 5
    rows_n = (len(picks) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(cols * 2.9, rows_n * 3.1))
    axes = axes.flatten()
    for ax, r in zip(axes, picks):
        img = Image.open(root / args.data_dir / args.split / r["true_name"] / r["filename"]).convert("RGB")
        ax.imshow(img, interpolation="nearest")
        ax.set_title(
            f"真值: {r['true_name']}\n预测: {r['pred_name']} ({float(r['confidence']) * 100:.0f}%)",
            fontsize=9,
            color="#C62828",
        )
        ax.axis("off")
    for ax in axes[len(picks):]:
        ax.axis("off")
    fig.suptitle(f"验证集高置信度错例 Top-{len(picks)}（可能包含标注噪声）", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / f"{args.prefix}error_grid.png", dpi=160)
    print(f"已保存 {out_dir / f'{args.prefix}error_grid.png'}")


if __name__ == "__main__":
    main()