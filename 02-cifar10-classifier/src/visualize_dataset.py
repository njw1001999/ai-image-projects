"""数据集样例图：每类随机 3 张，展示 10 类 32x32 图片。"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "cifar10_subset"
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(data_dir / "labels.csv", newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "train"]

    rng = random.Random(7)
    fig, axes = plt.subplots(3, len(CLASS_NAMES), figsize=(16, 5.2))
    for col, name in enumerate(CLASS_NAMES):
        subset = [r for r in rows if r["class_name"] == name]
        picks = rng.sample(subset, 3)
        for row_i, r in enumerate(picks):
            ax = axes[row_i, col]
            img = Image.open(data_dir / r["relative_path"]).convert("RGB")
            ax.imshow(img, interpolation="nearest")
            ax.axis("off")
            if row_i == 0:
                ax.set_title(name, fontsize=10)

    fig.suptitle("CIFAR-10 子集数据样例（训练集，每类随机 3 张）", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "dataset_preview.png", dpi=160)
    print(f"已生成 {out_dir / 'dataset_preview.png'}")


if __name__ == "__main__":
    main()