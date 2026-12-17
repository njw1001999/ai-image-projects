"""多模型 TTA 集成评估。

用法:
  python ensemble.py --checkpoints outputs_v2/resnet50/best.pt outputs/convnext_base/best.pt
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from train import MEAN, STD, build_model, set_bn_eval

ROOT = os.path.dirname(os.path.abspath(__file__))


def load_val_paths(data_dir, csv_path):
    import csv
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val"]
    paths = [os.path.join(data_dir, r["filepath"].replace("\\", "/")) for r in rows]
    labels = np.array([int(r["label"]) for r in rows])
    return paths, labels


@torch.no_grad()
def predict_tta(model, paths, img_size, device, batch_size=128):
    tf_small = transforms.Compose([
        transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    tf_big = transforms.Compose([
        transforms.Resize(int(img_size * 1.14), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    # 2 视图 TTA：原图 + 水平翻转（256 center crop 在小图上反而有害）
    views = []
    for flip in (False, True):
        probs = []
        for i in range(0, len(paths), batch_size):
            batch_paths = paths[i:i + batch_size]
            imgs = []
            for p in batch_paths:
                img = Image.open(p).convert("RGB")
                if flip:
                    img = img.transpose(Image.FLIP_LEFT_RIGHT)
                imgs.append(tf_small(img))
            x = torch.stack(imgs).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            probs.append(F.softmax(logits.float(), 1).cpu())
        views.append(torch.cat(probs))
    return torch.stack(views).mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "cifar10_subset"))
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "ensemble"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    csv_path = os.path.join(args.data, "labels.csv")
    paths, labels = load_val_paths(args.data, csv_path)
    print("val:", len(paths))

    all_probs, member_accs = [], []
    for ckpt_path in args.checkpoints:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        name = ckpt["model"]
        model = build_model(name, 10)
        model.load_state_dict(ckpt["state_dict"])
        model.to(device).eval()
        if device == "cuda":
            model = model.to(memory_format=torch.channels_last)
        prob = predict_tta(model, paths, args.img_size, device)
        acc = (prob.argmax(1).numpy() == labels).mean()
        member_accs.append(float(acc))
        all_probs.append(prob)
        print(f"{name:14s} {os.path.basename(os.path.dirname(ckpt_path)):16s} TTA acc = {acc:.4f}")
        del model
        torch.cuda.empty_cache()

    prob = torch.stack(all_probs).mean(0)
    pred = prob.argmax(1).numpy()
    acc = (pred == labels).mean()
    print(f"\nENSEMBLE ({len(all_probs)} models) acc = {acc:.4f}  errors = {int((pred != labels).sum())}/{len(labels)}")

    cm = np.zeros((10, 10), dtype=np.int64)
    for t, p in zip(labels, pred):
        cm[t, p] += 1
    names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    per_class = {names[c]: float(cm[c, c] / cm[c].sum()) for c in range(10)}

    os.makedirs(args.out, exist_ok=True)
    result = dict(members=args.checkpoints, member_tta_acc=member_accs,
                  ensemble_tta_acc=float(acc), per_class=per_class,
                  confusion_matrix=cm.tolist())
    with open(os.path.join(args.out, "ensemble_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(10)); ax.set_yticks(range(10))
        ax.set_xticklabels(names, rotation=45, ha="right"); ax.set_yticklabels(names)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"Ensemble confusion matrix (acc={acc:.4f})")
        for i in range(10):
            for j in range(10):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
        fig.colorbar(im)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "ensemble_confusion_matrix.png"), dpi=160)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
