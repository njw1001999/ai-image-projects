"""训练 CIFAR-10 子集分类器（WRN + RandAugment + MixUp/CutMix + 过采样 + EMA）。

改进点（相对 v1）：
- MixUp(α=0.2) + CutMix(α=1.0) 随机切换，软标签交叉熵；
- 弱类过采样（默认 bird/cat 1.3×，WeightedRandomSampler）；
- EMA decay 0.998（300 epoch 量级更合适），同时评估原始/EMA 权重取优；
- patience=30 早停（min 150 epochs，避免余弦退火早期误停）。

用法：
    python src/train.py --epochs 300 --out-dir outputs_v2
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms

from dataset import CIFAR10Package
from model import build_model, count_parameters

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


class Cutout:
    """随机挖去 size x size 方块（归一化后填 0，即均值像素）。"""

    def __init__(self, size: int = 8):
        self.size = size

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.size <= 0:
            return img
        h, w = img.shape[1], img.shape[2]
        cy = random.randint(0, h - 1)
        cx = random.randint(0, w - 1)
        half = self.size // 2
        y1, y2 = max(0, cy - half), min(h, cy + half)
        x1, x2 = max(0, cx - half), min(w, cx + half)
        img = img.clone()
        img[:, y1:y2, x1:x2] = 0.0
        return img


class EMA:
    """指数滑动平均权重。"""

    def __init__(self, model: nn.Module, decay: float = 0.998):
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def build_train_transform(use_randaugment: bool = True, cutout_size: int = 0):
    ops = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
    ]
    if use_randaugment:
        ops.append(transforms.RandAugment(num_ops=1, magnitude=7))
    ops += [
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ]
    if cutout_size > 0:
        ops.append(Cutout(cutout_size))
    return transforms.Compose(ops)


def build_eval_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])


def mixup_cutmix(
    x: torch.Tensor,
    y: torch.Tensor,
    mixup_alpha: float = 0.2,
    cutmix_alpha: float = 1.0,
    prob: float = 0.5,
    switch_prob: float = 0.5,
):
    """返回 (x_mixed, y_a, y_b, lam)。lam=1 表示未混合。"""
    if prob <= 0 or random.random() > prob:
        return x, y, y, 1.0

    perm = torch.randperm(x.size(0), device=x.device)
    y_b = y[perm]

    if random.random() < switch_prob or cutmix_alpha <= 0:
        # MixUp
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        lam = max(lam, 1.0 - lam)  # 保证主样本占优，稳定训练
        x_mixed = lam * x + (1.0 - lam) * x[perm]
        return x_mixed, y, y_b, lam

    # CutMix
    lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
    lam = max(lam, 1.0 - lam)
    h, w = x.size(2), x.size(3)
    cut_rat = math.sqrt(1.0 - lam)
    cut_w, cut_h = int(w * cut_rat), int(h * cut_rat)
    cx, cy = np.random.randint(w), np.random.randint(h)
    x1 = int(np.clip(cx - cut_w // 2, 0, w))
    x2 = int(np.clip(cx + cut_w // 2, 0, w))
    y1 = int(np.clip(cy - cut_h // 2, 0, h))
    y2 = int(np.clip(cy + cut_h // 2, 0, h))
    x_mixed = x.clone()
    x_mixed[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
    lam_actual = 1.0 - (x2 - x1) * (y2 - y1) / (w * h)
    return x_mixed, y, y_b, lam_actual


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total


def parse_oversample(spec: str) -> dict[str, float]:
    weights: dict[str, float] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        name, value = part.split(":")
        if name not in CLASS_NAMES:
            raise ValueError(f"未知类别: {name}")
        weights[name] = float(value)
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 CIFAR-10 子集分类器")
    parser.add_argument("--data-dir", default="data/cifar10_subset")
    parser.add_argument("--out-dir", default="outputs_v2")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.15)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--ema-decay", type=float, default=0.998)
    parser.add_argument("--eval-freq", type=int, default=5)
    parser.add_argument("--patience", type=int, default=30, help="早停耐心值（epoch），0 表示关闭")
    parser.add_argument("--min-epochs", type=int, default=150, help="早停前至少训练的 epoch 数")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--depth", type=int, default=16)
    parser.add_argument("--widen", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--mixup-alpha", type=float, default=0.2, help="0 表示关闭 MixUp")
    parser.add_argument("--cutmix-alpha", type=float, default=1.0, help="0 表示关闭 CutMix")
    parser.add_argument("--mix-prob", type=float, default=0.5, help="每个 batch 应用混合增强的概率")
    parser.add_argument("--switch-prob", type=float, default=0.5, help="混合时选 MixUp 的概率（否则 CutMix）")
    parser.add_argument("--oversample", default="bird:1.3,cat:1.3", help="弱类过采样权重，如 bird:1.3,cat:1.3")
    parser.add_argument("--cutout", type=int, default=0, help="Cutout 尺寸，0 表示关闭")
    parser.add_argument("--in-memory", action="store_true", help="图片全部载入内存，加速小图训练")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-randaugment", action="store_true")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / args.data_dir
    out_dir = project_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not args.no_amp) and device.type == "cuda"

    train_tf = build_train_transform(not args.no_randaugment, args.cutout)
    eval_tf = build_eval_transform()
    train_set = CIFAR10Package(data_dir, "train", transform=train_tf, in_memory=args.in_memory)
    val_set = CIFAR10Package(data_dir, "val", transform=eval_tf, in_memory=args.in_memory)

    loader_kw = dict(num_workers=args.workers, pin_memory=True)
    if args.workers > 0:
        loader_kw.update(persistent_workers=True, prefetch_factor=4)

    # 弱类过采样
    oversample = parse_oversample(args.oversample)
    if oversample:
        labels = np.array([label for _, label, _ in train_set.items])
        sample_w = np.ones(len(labels), dtype=np.float64)
        for cls_name, factor in oversample.items():
            sample_w[labels == CLASS_NAMES.index(cls_name)] = factor
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_w, dtype=torch.double),
            num_samples=len(train_set),
            replacement=True,
        )
        train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, drop_last=True, **loader_kw)
    else:
        train_loader = DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kw
        )
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False, **loader_kw)

    model = build_model(len(CLASS_NAMES), args.depth, args.widen, args.dropout).to(device)
    ema = EMA(model, args.ema_decay)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd, nesterov=True
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def lr_lambda(epoch: int) -> float:
        if epoch < args.warmup:
            return (epoch + 1) / args.warmup
        progress = (epoch - args.warmup) / max(1, args.epochs - args.warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    log_path = out_dir / "train.log"
    log_f = open(log_path, "w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    log(f"设备: {device} | AMP: {amp} | 参数量: {count_parameters(model) / 1e6:.2f}M")
    log(f"训练样本: {len(train_set)} | 验证样本: {len(val_set)}")
    log(
        f"epochs={args.epochs} bs={args.batch_size} lr={args.lr} wd={args.wd} ls={args.label_smoothing} "
        f"ema={args.ema_decay} seed={args.seed}"
    )
    log(
        f"mixup α={args.mixup_alpha} cutmix α={args.cutmix_alpha} prob={args.mix_prob} "
        f"switch={args.switch_prob} | 过采样: {oversample or '无'} | "
        f"patience={args.patience} (min {args.min_epochs})"
    )

    history: list[dict] = []
    history_path = out_dir / "history.csv"
    best_acc = 0.0
    best_epoch = 0
    since_best = 0
    t_start = time.time()

    for epoch in range(args.epochs):
        model.train()
        t0 = time.time()
        running_loss = 0.0
        correct = seen = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x, y_a, y_b, lam = mixup_cutmix(
                x, y,
                mixup_alpha=args.mixup_alpha,
                cutmix_alpha=args.cutmix_alpha,
                prob=args.mix_prob,
                switch_prob=args.switch_prob,
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                logits = model(x)
                loss = lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)

            with torch.no_grad():
                pred = logits.argmax(1)
                correct += (lam * (pred == y_a).float() + (1.0 - lam) * (pred == y_b).float()).sum().item()
            running_loss += loss.item() * y.numel()
            seen += y.numel()

        scheduler.step()
        train_loss = running_loss / max(1, seen)
        train_acc = correct / max(1, seen)
        lr_now = optimizer.param_groups[0]["lr"]

        val_acc_raw = float("nan")
        val_acc_ema = float("nan")
        stopped = False
        if (epoch + 1) % args.eval_freq == 0 or epoch + 1 == args.epochs:
            val_acc_raw = evaluate(model, val_loader, device)
            val_acc_ema = evaluate(ema.ema, val_loader, device)
            best_local = max(val_acc_raw, val_acc_ema)
            if best_local > best_acc:
                best_acc = best_local
                best_epoch = epoch + 1
                since_best = 0
                best_state = model if val_acc_raw >= val_acc_ema else ema.ema
                torch.save(
                    {
                        "state_dict": best_state.state_dict(),
                        "epoch": epoch + 1,
                        "val_acc": best_local,
                        "source": "raw" if val_acc_raw >= val_acc_ema else "ema",
                        "arch": {"depth": args.depth, "widen": args.widen, "dropout": args.dropout},
                        "class_names": CLASS_NAMES,
                        "normalize": {"mean": CIFAR_MEAN, "std": CIFAR_STD},
                        "seed": args.seed,
                    },
                    out_dir / "best_model.pth",
                )
            else:
                since_best += args.eval_freq
            if (
                args.patience > 0
                and since_best >= args.patience
                and epoch + 1 >= args.min_epochs
                and epoch + 1 != args.epochs
            ):
                stopped = True

        row = {
            "epoch": epoch + 1,
            "lr": round(lr_now, 6),
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_acc_raw": "" if math.isnan(val_acc_raw) else round(val_acc_raw, 4),
            "val_acc_ema": "" if math.isnan(val_acc_ema) else round(val_acc_ema, 4),
            "epoch_time_s": round(time.time() - t0, 2),
        }
        history.append(row)
        with open(history_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerows(history)

        if (epoch + 1) % args.eval_freq == 0 or epoch + 1 == args.epochs:
            log(
                f"epoch {epoch + 1:>3}/{args.epochs} | lr {lr_now:.4f} | "
                f"loss {train_loss:.4f} | train {train_acc * 100:.2f}% | "
                f"val raw {val_acc_raw * 100:.2f}% | val ema {val_acc_ema * 100:.2f}% | "
                f"best {best_acc * 100:.2f}% @ {best_epoch} | {row['epoch_time_s']:.1f}s"
            )

        if stopped:
            log(f"早停：best 已 {since_best} 个 epoch 未提升（best={best_acc * 100:.2f}% @ epoch {best_epoch}）")
            break

    torch.save(
        {
            "state_dict": ema.ema.state_dict(),
            "epoch": epoch + 1,
            "arch": {"depth": args.depth, "widen": args.widen, "dropout": args.dropout},
            "class_names": CLASS_NAMES,
            "normalize": {"mean": CIFAR_MEAN, "std": CIFAR_STD},
        },
        out_dir / "last_model.pth",
    )

    total_min = (time.time() - t_start) / 60
    log(f"训练完成（{epoch + 1} epochs，{total_min:.1f} 分钟）。验证集最优: {best_acc * 100:.2f}% @ epoch {best_epoch}")
    log_f.close()


if __name__ == "__main__":
    main()