"""构建 CIFAR-10 子集数据包（训练集 1000/类，验证集 100/类，附 CSV 映射）。

数据来源：官方 CIFAR-10 python 版本（cifar-10-batches-py）。
- 训练集：从官方 train 集（50000 张）中按类别分层随机抽样，每类 1000 张，共 10000 张；
- 验证集：从官方 test 集（10000 张）中按类别分层随机抽样，每类 100 张，共 1000 张；
- 抽样使用固定随机种子，保证可复现。

输出目录结构（--out 默认 data/cifar10_subset）：
    train/<class_name>/train_<class_name>_XXXX.png   每类 1000 张
    val/<class_name>/val_<class_name>_XXXX.png       每类 100 张
    labels.csv      全部样本的文件名 <-> 标签映射（含 split 列）
    train.csv       训练集映射
    val.csv         验证集映射

CSV 列：filename, relative_path, label, class_name, split
"""
from __future__ import annotations

import argparse
import csv
import pickle
import random
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

TRAIN_PER_CLASS = 1000
VAL_PER_CLASS = 100
SEED = 42


def extract_if_needed(raw_dir: Path) -> Path:
    """解压 cifar-10-python.tar.gz（若尚未解压）。"""
    batch_dir = raw_dir / "cifar-10-batches-py"
    if (batch_dir / "test_batch").exists():
        return batch_dir
    tar_path = raw_dir / "cifar-10-python.tar.gz"
    if not tar_path.exists():
        raise FileNotFoundError(
            f"未找到 {tar_path}，请先下载："
            "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
        )
    print(f"解压 {tar_path.name} ...")
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(raw_dir)
    return batch_dir


def load_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """读取单个 CIFAR-10 批次，返回 (N,3,32,32) uint8 图像与 (N,) 标签。"""
    with open(path, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    data = d[b"data"].reshape(-1, 3, 32, 32)
    labels = np.asarray(d[b"labels"], dtype=np.int64)
    return data, labels


def stratified_indices(labels: np.ndarray, per_class: int, rng: random.Random) -> list[int]:
    """按类别分层抽样，返回索引列表。"""
    chosen: list[int] = []
    for cls in range(len(CLASS_NAMES)):
        idx = np.flatnonzero(labels == cls).tolist()
        rng.shuffle(idx)
        if len(idx) < per_class:
            raise ValueError(f"类别 {cls} 样本不足：{len(idx)} < {per_class}")
        chosen.extend(idx[:per_class])
    rng.shuffle(chosen)
    return chosen


def save_split(
    images: np.ndarray,
    labels: np.ndarray,
    indices: list[int],
    split: str,
    out_root: Path,
    counter: dict[str, int],
    rows: list[dict],
) -> None:
    """把抽样图片保存为 PNG，并记录 CSV 行。"""
    for i in indices:
        cls = int(labels[i])
        cls_name = CLASS_NAMES[cls]
        n = counter[cls_name]
        counter[cls_name] += 1
        filename = f"{split}_{cls_name}_{n:04d}.png"
        rel = f"{split}/{cls_name}/{filename}"
        dst = out_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        arr = images[i].transpose(1, 2, 0)  # CHW -> HWC
        Image.fromarray(arr).save(dst, format="PNG", optimize=True)
        rows.append(
            {
                "filename": filename,
                "relative_path": rel,
                "label": cls,
                "class_name": cls_name,
                "split": split,
            }
        )


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = ["filename", "relative_path", "label", "class_name", "split"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="构建 CIFAR-10 子集数据包")
    parser.add_argument("--raw", default="data/raw", help="原始数据目录（含 tar.gz）")
    parser.add_argument("--out", default="data/cifar10_subset", help="输出目录")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--force", action="store_true", help="覆盖已存在的数据包")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    raw_dir = project_root / args.raw
    out_root = project_root / args.out

    if (out_root / "labels.csv").exists() and not args.force:
        print(f"数据包已存在：{out_root}（如需重建请加 --force）")
        return

    batch_dir = extract_if_needed(raw_dir)

    print("读取官方 train 集 ...")
    xs, ys = [], []
    for b in range(1, 6):
        x, y = load_batch(batch_dir / f"data_batch_{b}")
        xs.append(x)
        ys.append(y)
    train_x = np.concatenate(xs)
    train_y = np.concatenate(ys)

    print("读取官方 test 集 ...")
    test_x, test_y = load_batch(batch_dir / "test_batch")

    rng = random.Random(args.seed)
    train_idx = stratified_indices(train_y, TRAIN_PER_CLASS, rng)
    val_idx = stratified_indices(test_y, VAL_PER_CLASS, rng)

    rows: list[dict] = []
    counter = {name: 0 for name in CLASS_NAMES}
    print(f"保存训练集 {len(train_idx)} 张 ...")
    save_split(train_x, train_y, train_idx, "train", out_root, counter, rows)
    counter = {name: 0 for name in CLASS_NAMES}
    print(f"保存验证集 {len(val_idx)} 张 ...")
    save_split(test_x, test_y, val_idx, "val", out_root, counter, rows)

    write_csv(out_root / "labels.csv", rows)
    write_csv(out_root / "train.csv", [r for r in rows if r["split"] == "train"])
    write_csv(out_root / "val.csv", [r for r in rows if r["split"] == "val"])

    print("完成。类别分布：")
    for name in CLASS_NAMES:
        n_tr = sum(1 for r in rows if r["split"] == "train" and r["class_name"] == name)
        n_va = sum(1 for r in rows if r["split"] == "val" and r["class_name"] == name)
        print(f"  {name:>10}: train {n_tr:>4} | val {n_va:>3}")
    print(f"CSV: {out_root / 'labels.csv'}")


if __name__ == "__main__":
    main()