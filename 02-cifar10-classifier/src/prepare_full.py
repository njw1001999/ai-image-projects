"""构建 50,000 张全量训练集（官方 train 集全部图片）+ 现有 1,000 张验证集。

输出 data/cifar10_full/：
    train/<class>/*.png   每类 5000 张，共 50000
    val/<class>/*.png     复用现有验证集（1000 张，来自官方 test）
    labels.csv / train.csv / val.csv
"""
from __future__ import annotations

import csv
import pickle
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def load_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    return d[b"data"].reshape(-1, 3, 32, 32), np.asarray(d[b"labels"], dtype=np.int64)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw = root / "data" / "raw" / "cifar-10-batches-py"
    out = root / "data" / "cifar10_full"
    subset = root / "data" / "cifar10_subset"

    rows: list[dict] = []
    counters = {name: 0 for name in CLASS_NAMES}

    print("写入 50,000 张训练图片 ...")
    for b in range(1, 6):
        images, labels = load_batch(raw / f"data_batch_{b}")
        for img, lab in zip(images, labels):
            cls = int(lab)
            name = CLASS_NAMES[cls]
            n = counters[name]
            counters[name] += 1
            filename = f"train_{name}_{n:05d}.png"
            rel = f"train/{name}/{filename}"
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img.transpose(1, 2, 0)).save(dst, format="PNG", optimize=True)
            rows.append({"filename": filename, "relative_path": rel, "label": cls, "class_name": name, "split": "train"})
        print(f"  batch {b} 完成")

    print("复制现有验证集 ...")
    val_rows = []
    for p in sorted((subset / "val").rglob("*.png")):
        rel = p.relative_to(subset / "val")
        dst = out / "val" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        val_rows.append(
            {
                "filename": p.name,
                "relative_path": f"val/{rel.as_posix()}",
                "label": CLASS_NAMES.index(p.parent.name),
                "class_name": p.parent.name,
                "split": "val",
            }
        )

    all_rows = rows + val_rows
    fields = ["filename", "relative_path", "label", "class_name", "split"]
    for name, subset_rows in (("labels.csv", all_rows), ("train.csv", rows), ("val.csv", val_rows)):
        with open(out / name, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(subset_rows)

    print(f"完成：train {len(rows)}，val {len(val_rows)}，CSV {out / 'labels.csv'}")


if __name__ == "__main__":
    main()