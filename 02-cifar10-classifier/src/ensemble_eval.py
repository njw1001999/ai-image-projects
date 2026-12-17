"""多模型集成评估：对若干 checkpoints 的 softmax 概率求平均（可选每个模型开 TTA）。

用法：
    python src/ensemble_eval.py --ckpts outputs_v2/best_model.pth outputs_v3/best_model.pth \
        --holdout-npz data/raw/test_holdout.npz --out-dir outputs_ensemble
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import CIFAR10Package
from evaluate import (
    CLASS_NAMES,
    HoldoutDataset,
    WithFilename,
    load_checkpoint,
    plot_confusion,
    wilson_ci,
)
from train import build_eval_transform


@torch.no_grad()
def probs_all(model, loader, device, tta_mode: str = "none"):
    """tta_mode: none / flip（水平翻转）/ multicrop（5 裁剪 × 翻转，概率平均）。"""
    outs, labels = [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        probs = [torch.softmax(model(x).float(), dim=1)]
        if tta_mode == "flip":
            probs.append(torch.softmax(model(torch.flip(x, dims=[3])).float(), dim=1))
        elif tta_mode == "multicrop":
            xp = F.pad(x, (4, 4, 4, 4))  # 0 填充即均值像素
            offsets = [(0, 0), (0, 8), (8, 0), (8, 8), (4, 4)]
            for dy, dx in offsets:
                view = xp[:, :, dy:dy + 32, dx:dx + 32]
                probs.append(torch.softmax(model(view).float(), dim=1))
                probs.append(torch.softmax(model(torch.flip(view, dims=[3])).float(), dim=1))
        p = torch.stack(probs).mean(0)
        outs.append(p.cpu())
        labels.append(y)
    return torch.cat(outs), torch.cat(labels)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpts", nargs="+", required=True)
    parser.add_argument("--data-dir", default="data/cifar10_subset")
    parser.add_argument("--holdout-npz", default="")
    parser.add_argument("--out-dir", default="outputs_ensemble")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--tta", action="store_true", help="等价于 --tta-mode flip")
    parser.add_argument("--tta-mode", choices=["none", "flip", "multicrop"], default=None)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    tta_mode = args.tta_mode or ("flip" if args.tta else "none")

    root = Path(__file__).resolve().parents[1]
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = build_eval_transform()

    if args.holdout_npz:
        dataset = HoldoutDataset(root / args.holdout_npz, transform=tf)
        tag = "test_holdout_9000"
    else:
        dataset = WithFilename(CIFAR10Package(root / args.data_dir, "val", transform=tf))
        tag = "val_1000"

    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=args.workers, pin_memory=True)

    all_probs = []
    labels = None
    per_model = []
    for ckpt in args.ckpts:
        model, _ = load_checkpoint(root / ckpt, device)
        p, y = probs_all(model, loader, device, tta_mode=tta_mode)
        acc = (p.argmax(1) == y).float().mean().item()
        per_model.append({"ckpt": ckpt, "acc": round(acc, 4)})
        print(f"{ckpt}: {acc * 100:.2f}%")
        all_probs.append(p)
        labels = y

    probs = torch.stack(all_probs).mean(0)
    pred = probs.argmax(1)
    correct = int((pred == labels).sum())
    n = len(labels)
    acc = correct / n
    lo, hi = wilson_ci(correct, n)

    cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    for t, p in zip(labels.tolist(), pred.tolist()):
        cm[t, p] += 1

    with open(out_dir / f"{args.prefix}confusion_matrix.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + CLASS_NAMES)
        for i, name in enumerate(CLASS_NAMES):
            writer.writerow([name] + cm[i].tolist())

    plot_confusion(
        cm, acc,
        f"集成混淆矩阵（{tag} {n} 张，准确率 {acc * 100:.2f}%，95% CI {lo * 100:.2f}–{hi * 100:.2f}%）",
        out_dir / f"{args.prefix}confusion_matrix.png",
    )

    per_class = []
    for i, name in enumerate(CLASS_NAMES):
        mask = labels == i
        per_class.append(
            {"class_name": name, "num": int(mask.sum()), "accuracy": round((pred[mask] == labels[mask]).float().mean().item(), 4)}
        )

    summary = {
        "dataset": tag,
        "num_samples": n,
        "members": per_model,
        "tta": tta_mode,
        "ensemble_acc": round(acc, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "per_class": per_class,
    }
    with open(out_dir / f"{args.prefix}summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"集成 {tag}: {correct}/{n} = {acc * 100:.2f}%（95% CI {lo * 100:.2f}–{hi * 100:.2f}%）")
    print("逐类:", ", ".join(f"{r['class_name']} {r['accuracy'] * 100:.1f}" for r in per_class))


if __name__ == "__main__":
    main()