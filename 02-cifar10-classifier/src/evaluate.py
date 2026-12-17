"""评估模型：验证集或 9,000 张测试留出集，输出准确率（含 95% Wilson 置信区间）、
混淆矩阵、逐类准确率与逐样本预测明细。

TTA 实现：对原始图与水平翻转图分别做 softmax，再对概率求平均（不是对 argmax 投票）。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from dataset import CIFAR10Package
from model import build_model
from train import CIFAR_MEAN, CIFAR_STD, CLASS_NAMES, build_eval_transform

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


class WithFilename(Dataset):
    def __init__(self, base: CIFAR10Package):
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        x, y = self.base[index]
        return x, y, self.base.items[index][2]


class HoldoutDataset(Dataset):
    """从 test_holdout.npz 读取留出集。"""

    def __init__(self, npz_path: Path, transform=None):
        d = np.load(npz_path)
        self.images = d["images"]
        self.labels = d["labels"]
        self.filenames = d["filenames"]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        img = Image.fromarray(self.images[index].transpose(1, 2, 0))
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[index]), str(self.filenames[index])


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def load_checkpoint(path: Path, device: torch.device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    arch = ckpt.get("arch", {"depth": 16, "widen": 4, "dropout": 0.3})
    model = build_model(
        num_classes=len(ckpt.get("class_names", CLASS_NAMES)),
        depth=arch["depth"],
        widen=arch["widen"],
        dropout=arch["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_all(model, loader, device, tta: bool = False):
    """返回 (概率, 标签, 文件名)。TTA 为 softmax 概率平均。"""
    all_probs, all_true, all_files = [], [], []
    for x, y, files in loader:
        x = x.to(device, non_blocking=True)
        probs = torch.softmax(model(x).float(), dim=1)
        if tta:
            probs = (probs + torch.softmax(model(torch.flip(x, dims=[3])).float(), dim=1)) / 2.0
        all_probs.append(probs.cpu())
        all_true.append(y)
        all_files.extend(files)
    return torch.cat(all_probs), torch.cat(all_true), all_files


def plot_confusion(cm: np.ndarray, acc: float, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_title(title)
    thresh = cm.max() / 2
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="评估 CIFAR-10 子集模型")
    parser.add_argument("--data-dir", default="data/cifar10_subset")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--ckpt", default="outputs/best_model.pth")
    parser.add_argument("--holdout-npz", default="", help="设置后评估测试留出集（9000 张）")
    parser.add_argument("--prefix", default="", help="输出文件名前缀，如 holdout_")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_dir = root / args.data_dir
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, ckpt = load_checkpoint(root / args.ckpt, device)
    tf = build_eval_transform()

    if args.holdout_npz:
        dataset = HoldoutDataset(root / args.holdout_npz, transform=tf)
        prefix = args.prefix or "holdout_"
    else:
        dataset = WithFilename(CIFAR10Package(data_dir, "val", transform=tf))
        prefix = args.prefix

    loader_kw = dict(num_workers=args.workers, pin_memory=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, **loader_kw)

    probs, true, files = predict_all(model, loader, device, tta=False)
    probs_tta, _, _ = predict_all(model, loader, device, tta=True)

    pred = probs.argmax(1)
    pred_tta = probs_tta.argmax(1)
    n = len(true)
    correct = int((pred == true).sum())
    correct_tta = int((pred_tta == true).sum())
    acc = correct / n
    acc_tta = correct_tta / n
    lo, hi = wilson_ci(correct, n)
    lo_tta, hi_tta = wilson_ci(correct_tta, n)
    conf = probs.gather(1, pred.view(-1, 1)).squeeze(1)

    with open(out_dir / f"{prefix}predictions.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "true_label", "true_name", "pred_label", "pred_name", "confidence", "correct"])
        for fn, t, p, c in zip(files, true.tolist(), pred.tolist(), conf.tolist()):
            writer.writerow([fn, t, CLASS_NAMES[t], p, CLASS_NAMES[p], f"{c:.4f}", int(p == t)])

    cm = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    for t, p in zip(true.tolist(), pred.tolist()):
        cm[t, p] += 1

    with open(out_dir / f"{prefix}confusion_matrix.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred"] + CLASS_NAMES)
        for i, name in enumerate(CLASS_NAMES):
            writer.writerow([name] + cm[i].tolist())

    plot_confusion(
        cm, acc,
        f"混淆矩阵（{n} 张，准确率 {acc * 100:.2f}%，95% CI {lo * 100:.2f}–{hi * 100:.2f}%）",
        out_dir / f"{prefix}confusion_matrix.png",
    )

    per_class = []
    for i, name in enumerate(CLASS_NAMES):
        mask = true == i
        class_acc = (pred[mask] == true[mask]).float().mean().item()
        per_class.append({"class_name": name, "num": int(mask.sum()), "accuracy": round(class_acc, 4)})

    with open(out_dir / f"{prefix}per_class_accuracy.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["class_name", "num", "accuracy"])
        writer.writeheader()
        writer.writerows(per_class)

    fig, ax = plt.subplots(figsize=(9, 4.2))
    names = [r["class_name"] for r in per_class]
    accs = [r["accuracy"] * 100 for r in per_class]
    bars = ax.bar(names, accs, color="#4C72B0")
    ax.axhline(90, color="#C44E52", linestyle="--", linewidth=1, label="目标线 90%")
    ax.set_ylim(0, 105)
    ax.set_ylabel("准确率 (%)")
    ax.set_title("逐类验证准确率")
    for b, a in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{a:.1f}", ha="center", fontsize=8)
    ax.legend()
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}per_class_accuracy.png", dpi=160)
    plt.close(fig)

    if not prefix:
        hist_path = out_dir / "history.csv"
        if hist_path.exists():
            rows = list(csv.DictReader(open(hist_path, encoding="utf-8")))
            epochs = [int(r["epoch"]) for r in rows]
            train_loss = [float(r["train_loss"]) for r in rows]
            train_acc = [float(r["train_acc"]) * 100 for r in rows]
            val_raw = [(int(r["epoch"]), float(r["val_acc_raw"]) * 100) for r in rows if r.get("val_acc_raw")]
            val_ema = [(int(r["epoch"]), float(r["val_acc_ema"]) * 100) for r in rows if r.get("val_acc_ema")]

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
            ax1.plot(epochs, train_loss, color="#4C72B0")
            ax1.set_xlabel("Epoch")
            ax1.set_ylabel("训练损失")
            ax1.set_title("训练损失")

            ax2.plot(epochs, train_acc, color="#4C72B0", label="训练准确率")
            if val_raw:
                ax2.plot([p[0] for p in val_raw], [p[1] for p in val_raw], color="#55A868", label="验证准确率（原始权重）")
            if val_ema:
                ax2.plot([p[0] for p in val_ema], [p[1] for p in val_ema], color="#C44E52", label="验证准确率（EMA）")
            ax2.axhline(90, color="gray", linestyle="--", linewidth=1, label="目标线 90%")
            ax2.set_xlabel("Epoch")
            ax2.set_ylabel("准确率 (%)")
            ax2.set_title("准确率曲线")
            ax2.legend()
            fig.tight_layout()
            fig.savefig(out_dir / "training_curves.png", dpi=160)
            plt.close(fig)

    summary = {
        "checkpoint": str(args.ckpt),
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_source": ckpt.get("source"),
        "dataset": "test_holdout_9000" if args.holdout_npz else "val_1000",
        "num_samples": n,
        "correct": correct,
        "val_acc": round(acc, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "val_acc_tta": round(acc_tta, 4),
        "ci95_tta_low": round(lo_tta, 4),
        "ci95_tta_high": round(hi_tta, 4),
        "per_class": per_class,
    }
    with open(out_dir / f"{prefix}summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(
        f"{summary['dataset']}: {correct}/{n} = {acc * 100:.2f}% "
        f"(95% CI {lo * 100:.2f}–{hi * 100:.2f}%) | TTA {acc_tta * 100:.2f}% "
        f"(CI {lo_tta * 100:.2f}–{hi_tta * 100:.2f}%)"
    )
    print("逐类准确率:")
    for r in per_class:
        print(f"  {r['class_name']:>10}: {r['accuracy'] * 100:.2f}% ({r['num']} 张)")


if __name__ == "__main__":
    main()