"""CIFAR-10 子集 Dataset：按 labels.csv 读取图片与标签。"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


class CIFAR10Package(Dataset):
    """读取打包好的 CIFAR-10 子集（PNG + labels.csv）。

    Args:
        root: 数据包根目录（含 train/、val/、labels.csv）
        split: "train" 或 "val"
        transform: torchvision transforms
    """

    def __init__(self, root: str | Path, split: str = "train", transform=None, in_memory: bool = False):
        self.root = Path(root)
        self.transform = transform
        with open(self.root / "labels.csv", newline="", encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == split]
        if not rows:
            raise ValueError(f"{self.root / 'labels.csv'} 中没有 split={split} 的样本")
        self.items = [(r["relative_path"], int(r["label"]), r["filename"]) for r in rows]
        self.cache = None
        if in_memory:
            cache_path = self.root / "cache.npz"
            if cache_path.exists():
                with np.load(cache_path) as d:
                    self.cache = d[f"X_{split}"]
                if len(self.cache) != len(self.items):
                    raise ValueError(f"cache.npz 与 labels.csv 的 {split} 数量不一致")
            else:
                self.cache = np.stack(
                    [np.array(Image.open(self.root / rel).convert("RGB")) for rel, _, _ in self.items]
                )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        rel, label, _ = self.items[index]
        if self.cache is not None:
            img = Image.fromarray(self.cache[index])
        else:
            img = Image.open(self.root / rel).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label