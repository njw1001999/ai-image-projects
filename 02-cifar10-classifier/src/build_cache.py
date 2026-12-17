"""把 50k 训练集 + 1k 验证集打包成单个 cache.npz，供 Dataset 内存模式极速加载。

顺序严格与 data/cifar10_full/labels.csv 一致：
  train 行 = data_batch_1..5 顺序拼接
  val 行   = labels.csv 中 val 的顺序（与 prepare_full.py 的 sorted rglob 一致）
"""
from __future__ import annotations

import csv
import pickle
from pathlib import Path

import numpy as np
from PIL import Image


def load_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    return d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1), np.asarray(d[b"labels"], dtype=np.int64)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    full = root / "data" / "cifar10_full"
    raw = root / "data" / "raw" / "cifar-10-batches-py"

    with open(full / "labels.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]

    xs, ys = [], []
    for b in range(1, 6):
        x, y = load_batch(raw / f"data_batch_{b}")
        xs.append(x)
        ys.append(y)
    X_train = np.concatenate(xs)
    y_train = np.concatenate(ys)
    assert len(X_train) == len(train_rows), (len(X_train), len(train_rows))
    assert np.array_equal(y_train, np.array([int(r["label"]) for r in train_rows])), "train 顺序与 CSV 不一致"

    X_val = np.stack(
        [np.array(Image.open(full / r["relative_path"]).convert("RGB")) for r in val_rows]
    )
    y_val = np.array([int(r["label"]) for r in val_rows], dtype=np.int64)

    np.savez(full / "cache.npz", X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
    size = (full / "cache.npz").stat().st_size / 1e6
    print(f"cache.npz 完成：train {X_train.shape} val {X_val.shape}，{size:.1f} MB")


if __name__ == "__main__":
    main()