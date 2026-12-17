"""知识蒸馏：大 teacher 的软标签 → 小 student（压缩链路验证）。

用法：
    python src/distill.py --teacher outputs_v5/best_model.pth --student-widen 2 --epochs 80
说明：
    原计划 teacher=WRN-28-10，但 50k 上 300 epoch 约 8 小时，本脚本做成通用实现，
    先用 v5（WRN-16-4，50k）当 teacher 蒸馏到 WRN-16-2，验证蒸馏 + 量化链路。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import CIFAR10Package
from evaluate import load_checkpoint
from model import build_model, count_parameters
from train import CLASS_NAMES, build_eval_transform, build_train_transform

torch.backends.cudnn.benchmark = True


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="outputs_v5/best_model.pth")
    ap.add_argument("--data-dir", default="data/cifar10_full")
    ap.add_argument("--out-dir", default="outputs_kd")
    ap.add_argument("--student-depth", type=int, default=16)
    ap.add_argument("--student-widen", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--temp", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.3, help="硬标签损失权重")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = root / args.out_dir
    out.mkdir(exist_ok=True)
    log_f = open(out / "train.log", "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    teacher, _ = load_checkpoint(root / args.teacher, device)
    teacher.eval()
    student = build_model(depth=args.student_depth, widen=args.student_widen, dropout=0.3).to(device)
    log(f"teacher {args.teacher} | student WRN-{args.student_depth}-{args.student_widen} "
        f"{count_parameters(student) / 1e6:.2f}M | T={args.temp} α={args.alpha}")

    train_set = CIFAR10Package(root / args.data_dir, "train", transform=build_train_transform(True, 0), in_memory=True)
    val_set = CIFAR10Package(root / args.data_dir, "val", transform=build_eval_transform(), in_memory=True)
    train_loader = DataLoader(train_set, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                              pin_memory=True, drop_last=True, persistent_workers=True)
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False, num_workers=2)

    opt = torch.optim.SGD(student.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd, nesterov=True)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = 3 * len(train_loader)

    def lr_at(step):
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return args.lr * 0.5 * (1 + math.cos(math.pi * p))

    scaler = torch.amp.GradScaler("cuda")
    best_acc, best_epoch = 0.0, 0
    step = 0
    with open(out / "history.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_acc", "lr"])
        for epoch in range(1, args.epochs + 1):
            student.train()
            t0 = time.time()
            loss_sum = correct = total = 0
            for x, y in train_loader:
                for g in opt.param_groups:
                    g["lr"] = lr_at(step)
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.no_grad():
                    t_logits = teacher(x)
                with torch.autocast("cuda", dtype=torch.float16):
                    s_logits = student(x)
                    hard = F.cross_entropy(s_logits.float(), y, label_smoothing=0.1)
                    soft = F.kl_div(
                        F.log_softmax(s_logits.float() / args.temp, dim=1),
                        F.softmax(t_logits.float() / args.temp, dim=1),
                        reduction="batchmean",
                    ) * (args.temp ** 2)
                    loss = args.alpha * hard + (1 - args.alpha) * soft
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                loss_sum += loss.item() * y.numel()
                correct += (s_logits.argmax(1) == y).sum().item()
                total += y.numel()
                step += 1
            val_acc = evaluate(student, val_loader, device) if epoch % 5 == 0 or epoch == args.epochs else float("nan")
            writer.writerow([epoch, f"{loss_sum / total:.4f}", f"{correct / total:.4f}", f"{val_acc:.4f}", f"{lr_at(step):.5f}"])
            f.flush()
            if val_acc > best_acc:
                best_acc, best_epoch = val_acc, epoch
                torch.save({
                    "state_dict": student.state_dict(),
                    "arch": {"depth": args.student_depth, "widen": args.student_widen, "dropout": 0.3},
                    "class_names": CLASS_NAMES,
                    "epoch": epoch,
                    "source": f"kd_T{args.temp}_a{args.alpha}_from_{Path(args.teacher).stem}",
                    "val_acc": round(val_acc, 4),
                }, out / "best_model.pth")
            msg = f"epoch {epoch:3d}/{args.epochs} | loss {loss_sum / total:.4f} | train {correct / total * 100:.2f}%"
            if not math.isnan(val_acc):
                msg += f" | val {val_acc * 100:.2f}% | best {best_acc * 100:.2f}% @ {best_epoch}"
            msg += f" | {time.time() - t0:.1f}s"
            log(msg)

    summary = {
        "teacher": args.teacher,
        "student": f"WRN-{args.student_depth}-{args.student_widen}",
        "params_m": round(count_parameters(student) / 1e6, 3),
        "temperature": args.temp,
        "alpha_hard": args.alpha,
        "epochs": args.epochs,
        "best_val_acc": round(best_acc, 4),
        "best_epoch": best_epoch,
    }
    json.dump(summary, open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()