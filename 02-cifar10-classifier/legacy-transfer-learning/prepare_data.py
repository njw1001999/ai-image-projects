"""从 CIFAR-10 官方 python 包构建任务数据包。

输出结构:
  data/cifar10_subset/
    train/<class_name>/<class>_<idx>.png   每类 1000 张, 共 10000
    val/<class_name>/<class>_<idx>.png     每类 100 张, 共 1000
    labels.csv                              split,filepath,label,class_name
    class_names.txt
"""
import csv
import os
import pickle
import tarfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "cifar-10-batches-py")
TAR_PATH = os.path.join(DATA_DIR, "cifar-10-python.tar.gz")
OUT_DIR = os.path.join(DATA_DIR, "cifar10_subset")

TRAIN_PER_CLASS = 1000
VAL_PER_CLASS = 100
SEED = 42

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def load_batch(path):
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    data = d[b"data"]  # N x 3072, R/G/B 分通道
    labels = d[b"labels"]
    filenames = d[b"filenames"]
    return data, labels, filenames


def to_image(row):
    arr = row.reshape(3, 32, 32).transpose(1, 2, 0)  # HWC
    return Image.fromarray(arr, mode="RGB")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.isdir(RAW_DIR):
        print("解压", TAR_PATH)
        with tarfile.open(TAR_PATH, "r:gz") as tar:
            tar.extractall(DATA_DIR)

    # 合并官方训练集的 5 个 batch
    train_data, train_labels, train_fnames = [], [], []
    for i in range(1, 6):
        d, l, f = load_batch(os.path.join(RAW_DIR, f"data_batch_{i}"))
        train_data.append(d)
        train_labels += l
        train_fnames += f
    train_data = np.concatenate(train_data, axis=0)
    train_labels = np.array(train_labels)

    val_data, val_labels, val_fnames = load_batch(os.path.join(RAW_DIR, "test_batch"))
    val_labels = np.array(val_labels)

    rng = np.random.default_rng(SEED)
    rows = []
    for split, data, labels, fnames, per_class in [
        ("train", train_data, train_labels, train_fnames, TRAIN_PER_CLASS),
        ("val", val_data, val_labels, val_fnames, VAL_PER_CLASS),
    ]:
        for cls_idx, cls_name in enumerate(CLASSES):
            cls_dir = os.path.join(OUT_DIR, split, cls_name)
            os.makedirs(cls_dir, exist_ok=True)
            idxs = np.flatnonzero(labels == cls_idx)
            chosen = rng.choice(idxs, size=per_class, replace=False)
            for order, i in enumerate(chosen):
                fname = f"{cls_name}_{order:04d}.png"
                to_image(data[i]).save(os.path.join(cls_dir, fname))
                rows.append([split, f"{split}/{cls_name}/{fname}", int(labels[i]), cls_name])
            print(f"{split}/{cls_name}: {per_class} 张")

    with open(os.path.join(OUT_DIR, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "filepath", "label", "class_name"])
        w.writerows(rows)
    with open(os.path.join(OUT_DIR, "class_names.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(CLASSES))

    print("完成:", OUT_DIR, "共", len(rows), "张")


if __name__ == "__main__":
    main()
