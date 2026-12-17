"""构建测试留出集：官方 test 集 10,000 张中排除已用于验证的 1,000 张，剩余 9,000 张。

匹配方式：对 val/*.png 的像素内容做 MD5，与官方 test_batch 的原始像素逐一匹配，
确保排除的正是数据包中的验证图片（不依赖随机种子复现）。

产物：data/raw/test_holdout.npz（images uint8 N×3×32×32, labels, filenames）
"""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def h(arr: np.ndarray) -> str:
    return hashlib.md5(arr.tobytes()).hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    data_dir = root / "data" / "cifar10_subset"

    with open(raw_dir / "cifar-10-batches-py" / "test_batch", "rb") as f:
        d = pickle.load(f, encoding="bytes")
    images = d[b"data"].reshape(-1, 3, 32, 32)
    labels = np.asarray(d[b"labels"], dtype=np.int64)
    filenames = [fn.decode() if isinstance(fn, bytes) else fn for fn in d[b"filenames"]]

    # 官方 test 集按 (类别, 哈希) 建索引
    pool: dict[tuple[int, str], list[int]] = {}
    for i, (lab, img) in enumerate(zip(labels, images)):
        pool.setdefault((int(lab), h(img.transpose(1, 2, 0))), []).append(i)

    val_files = sorted((data_dir / "val").rglob("*.png"))
    assert len(val_files) == 1000, f"验证集应有 1000 张，实际 {len(val_files)}"

    matched: list[int] = []
    for p in val_files:
        cls = CLASS_NAMES.index(p.parent.name)
        key = (cls, h(np.array(Image.open(p).convert("RGB"))))
        candidates = pool.get(key, [])
        if not candidates:
            raise RuntimeError(f"未在 test 集找到对应图片: {p}")
        matched.append(candidates.pop(0))

    matched_set = set(matched)
    assert len(matched_set) == 1000, "匹配到重复索引，请检查"
    remain = [i for i in range(len(labels)) if i not in matched_set]
    assert len(remain) == 9000, f"留出集应为 9000 张，实际 {len(remain)}"

    holdout_labels = labels[remain]
    counts = {name: int((holdout_labels == i).sum()) for i, name in enumerate(CLASS_NAMES)}
    assert all(v == 900 for v in counts.values()), counts

    out = raw_dir / "test_holdout.npz"
    np.savez_compressed(
        out,
        images=images[remain],
        labels=holdout_labels,
        filenames=np.array([filenames[i] for i in remain]),
    )

    meta = {
        "total_test": int(len(labels)),
        "excluded_val": 1000,
        "holdout": len(remain),
        "per_class": counts,
        "source": "official cifar-10 test_batch minus packaged val images (pixel-hash match)",
    }
    with open(raw_dir / "test_holdout_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"完成：留出集 {len(remain)} 张 -> {out}（每类 {counts['airplane']} 张）")


if __name__ == "__main__":
    main()