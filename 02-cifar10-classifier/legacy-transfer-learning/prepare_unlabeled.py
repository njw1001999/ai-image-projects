"""导出 CIFAR-10 官方训练集中未被使用的 4 万张图（无标签），用于半监督/伪标签进阶实验。"""
import os
import pickle

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(ROOT, "data", "cifar-10-batches-py")
OUT = os.path.join(ROOT, "data", "extra_unlabeled.npy")
TRAIN_PER_CLASS = 1000
SEED = 42

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def main():
    data, labels = [], []
    for i in range(1, 6):
        with open(os.path.join(RAW_DIR, f"data_batch_{i}"), "rb") as f:
            d = pickle.load(f, encoding="bytes")
        data.append(d[b"data"])
        labels += d[b"labels"]
    data = np.concatenate(data, axis=0)
    labels = np.array(labels)

    rng = np.random.default_rng(SEED)
    used = set()
    for c in range(10):
        idxs = np.flatnonzero(labels == c)
        used.update(rng.choice(idxs, size=TRAIN_PER_CLASS, replace=False).tolist())

    keep = np.array([i for i in range(len(labels)) if i not in used])
    print("unlabeled:", len(keep), "per class:", np.bincount(labels[keep]))
    np.save(OUT, data[keep])
    print("saved", OUT, round(os.path.getsize(OUT) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
