"""CIFAR-10 子集图像分类训练脚本。

用法:
  python train.py --model convnext_tiny --epochs 30
数据: data/cifar10_subset/labels.csv (split,filepath,label,class_name)
"""
import argparse
import copy
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = os.path.dirname(os.path.abspath(__file__))
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class CsvImageDataset(Dataset):
    def __init__(self, csv_path, split, root, transform):
        with open(csv_path, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == split]
        self.paths = [os.path.join(root, r["filepath"].replace("\\", "/")) for r in rows]
        self.labels = [int(r["label"]) for r in rows]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]


def build_transforms(img_size, randaugment=False):
    ops = [
        transforms.Resize(int(img_size * 1.14), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([transforms.ColorJitter(0.2, 0.2, 0.2)], p=0.5),
    ]
    if randaugment:
        ops.append(transforms.RandAugment(num_ops=2, magnitude=5))
    ops += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    train_tf = transforms.Compose(ops)
    val_tf = transforms.Compose([
        transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, val_tf


def set_bn_eval(module):
    """冻结 BN 的 running 统计量（小数据集微调常用技巧）。"""
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.SyncBatchNorm)):
            m.eval()


def rand_bbox(size, lam):
    W, H = size[2], size[3]
    cut_rat = math.sqrt(1.0 - lam)
    cut_w, cut_h = int(W * cut_rat), int(H * cut_rat)
    cx, cy = np.random.randint(W), np.random.randint(H)
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    return bbx1, bby1, bbx2, bby2


def cutmix_batch(x, y, alpha):
    """返回混合图像与两套标签（CutMix）。"""
    lam = np.random.beta(alpha, alpha)
    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    idx = torch.randperm(x.size(0), device=x.device)
    x[:, :, bby1:bby2, bbx1:bbx2] = x[idx, :, bby1:bby2, bbx1:bbx2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size(-1) * x.size(-2)))
    return x, y, y[idx], lam


def build_model(name, num_classes):
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "resnet34":
        m = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    elif name == "convnext_small":
        m = models.convnext_small(weights=models.ConvNeXt_Small_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    elif name == "convnext_base":
        m = models.convnext_base(weights=models.ConvNeXt_Base_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    elif name == "vit_b_16":
        m = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
    elif name == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"unknown model {name}")
    return m


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    preds_all, labels_all = [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = criterion(logits, y)
        loss_sum += loss.float().item() * x.size(0)
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += x.size(0)
        preds_all.append(pred.cpu())
        labels_all.append(y.cpu())
    return (loss_sum / total, correct / total,
            torch.cat(preds_all).numpy(), torch.cat(labels_all).numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="convnext_tiny")
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "cifar10_subset"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--freeze-bn", action="store_true")
    ap.add_argument("--randaugment", action="store_true")
    ap.add_argument("--cutmix-prob", type=float, default=0.0)
    ap.add_argument("--cutmix-alpha", type=float, default=1.0)
    ap.add_argument("--freeze-stages", type=int, default=0,
                    help="冻结 backbone features 的前 N 个模块（ConvNeXt/ResNet 用）")
    ap.add_argument("--init", default="", help="从已有 checkpoint 初始化权重")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

    csv_path = os.path.join(args.data, "labels.csv")
    train_tf, val_tf = build_transforms(args.img_size, randaugment=args.randaugment)
    train_ds = CsvImageDataset(csv_path, "train", args.data, train_tf)
    val_ds = CsvImageDataset(csv_path, "val", args.data, val_tf)
    print(f"train {len(train_ds)} | val {len(val_ds)}")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True, drop_last=True,
                              persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False,
                            num_workers=args.workers, pin_memory=True)

    model = build_model(args.model, 10).to(device)
    model = model.to(memory_format=torch.channels_last)
    if args.init:
        init = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(init["state_dict"])
        print(f"initialized from {args.init} (acc={init.get('acc')})")
    if args.freeze_stages > 0 and hasattr(model, "features"):
        for p in model.features[:args.freeze_stages].parameters():
            p.requires_grad = False
        print(f"frozen features[:{args.freeze_stages}]")
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 参数 EMA（含 BN buffer 直接同步）
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
    ema_state_fp = {k: v.detach().clone() for k, v in model.state_dict().items()
                    if v.is_floating_point() and ("running_" in k or "num_batches" in k)}

    out_dir = os.path.join(args.out, args.model)
    os.makedirs(out_dir, exist_ok=True)
    history = []
    best_acc, best_state, best_kind = -1.0, None, "raw"
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.freeze_bn:
            set_bn_eval(model)
        t0 = time.time()
        loss_sum, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            x = x.to(memory_format=torch.channels_last)
            optimizer.zero_grad(set_to_none=True)
            if args.cutmix_prob > 0 and np.random.rand() < args.cutmix_prob:
                x, ya, yb, lam = cutmix_batch(x, y, args.cutmix_alpha)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
                    loss = lam * criterion(logits, ya) + (1 - lam) * criterion(logits, yb)
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(x)
                    loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            with torch.no_grad():
                ema_decay = min(args.ema_decay, (1 + global_step) / (10 + global_step))
                for k, v in model.state_dict().items():
                    if k in ema_state_fp:
                        ema_state_fp[k].copy_(v)
                    elif k in ema_state:
                        ema_state[k].mul_(ema_decay).add_(v.detach(), alpha=1 - ema_decay)

            loss_sum += loss.float().item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += x.size(0)

        train_loss, train_acc = loss_sum / total, correct / total
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

        ema_model = copy.deepcopy(model)
        ema_model.load_state_dict({**ema_model.state_dict(), **ema_state})
        ema_loss, ema_acc, _, _ = evaluate(ema_model, val_loader, criterion, device)
        del ema_model
        torch.cuda.empty_cache()

        lr_now = optimizer.param_groups[0]["lr"]
        rec = dict(epoch=epoch, train_loss=train_loss, train_acc=train_acc,
                   val_loss=val_loss, val_acc=val_acc,
                   ema_val_loss=ema_loss, ema_val_acc=ema_acc,
                   lr=lr_now, sec=round(time.time() - t0, 1))
        history.append(rec)
        print(json.dumps(rec, ensure_ascii=False))

        if val_acc > best_acc:
            best_acc, best_kind = val_acc, "raw"
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ema_acc > best_acc:
            best_acc, best_kind = ema_acc, "ema"
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            for k, v in ema_state.items():
                best_state[k] = v.detach().clone()
        with open(os.path.join(out_dir, "history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        torch.save({"model": args.model, "state_dict": best_state, "acc": best_acc,
                    "kind": best_kind, "args": vars(args)},
                   os.path.join(out_dir, "best.pt"))
        print(f"[epoch {epoch}] best {best_acc:.4f} ({best_kind})")

    # ---------- 最终评估：best 权重 + TTA ----------
    model.load_state_dict(best_state)
    model.eval()
    _val_loss, raw_acc, preds, labels = evaluate(model, val_loader, criterion, device)

    @torch.no_grad()
    def tta_predict(model, loader, img_size):
        model.eval()
        probs, gts = [], []
        tf_small = transforms.Compose([
            transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        tf_big = transforms.Compose([
            transforms.Resize(int(img_size * 1.14), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        paths = loader.dataset.paths
        labels_arr = loader.dataset.labels
        for tf in (tf_small, tf_big):
            for flip in (False, True):
                batch, n = [], 0
                for p in paths:
                    img = Image.open(p).convert("RGB")
                    if flip:
                        img = img.transpose(Image.FLIP_LEFT_RIGHT)
                    batch.append(tf(img))
                    if len(batch) == 128 or n == len(paths) - 1:
                        x = torch.stack(batch).to(device)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            out = model(x)
                        probs.append(torch.softmax(out.float(), 1).cpu())
                        batch = []
                    n += 1
        prob = torch.cat(probs).view(4, -1, 10).mean(0)
        pred = prob.argmax(1).numpy()
        gts = np.array(labels_arr)
        return (pred == gts).mean(), pred, gts

    tta_acc, tta_preds, tta_labels = tta_predict(model, val_loader, args.img_size)

    # 混淆矩阵 + 每类指标
    num_classes = 10
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(tta_labels, tta_preds):
        cm[t, p] += 1
    per_class = {}
    for c in range(num_classes):
        tp = cm[c, c]
        per_class[c] = dict(acc=float(tp / cm[c].sum()), support=int(cm[c].sum()))
    np.save(os.path.join(out_dir, "confusion_matrix.npy"), cm)

    metrics = dict(model=args.model, best_epoch_acc=float(best_acc), best_kind=best_kind,
                   raw_acc=float(raw_acc), tta_acc=float(tta_acc), per_class=per_class,
                   confusion_matrix=cm.tolist(), epochs=args.epochs,
                   train_size=len(train_ds), val_size=len(val_ds))
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion_matrix"}, ensure_ascii=False, indent=2))

    # 曲线与混淆矩阵图
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        ep = [h["epoch"] for h in history]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        axes[0].plot(ep, [h["train_loss"] for h in history], label="train loss")
        axes[0].plot(ep, [h["val_loss"] for h in history], label="val loss")
        axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend(); axes[0].grid(alpha=.3)
        axes[0].set_title("Loss")
        axes[1].plot(ep, [h["train_acc"] for h in history], label="train acc")
        axes[1].plot(ep, [h["val_acc"] for h in history], label="val acc (raw)")
        axes[1].plot(ep, [h["ema_val_acc"] for h in history], label="val acc (EMA)", linestyle="--")
        axes[1].axhline(0.99, color="r", linestyle=":", label="99% target")
        axes[1].set_xlabel("epoch"); axes[1].set_ylabel("accuracy"); axes[1].legend(); axes[1].grid(alpha=.3)
        axes[1].set_title("Accuracy")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "curves.png"), dpi=160)

        fig2, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(cm, cmap="Blues")
        names = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xticklabels(names, rotation=45, ha="right"); ax.set_yticklabels(names)
        ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Confusion matrix (TTA)")
        for i in range(10):
            for j in range(10):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
        fig2.colorbar(im)
        fig2.tight_layout()
        fig2.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=160)
        print("plots saved")
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
