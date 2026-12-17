"""t-SNE 可视化：模型倒数第二层特征在 2D 上的类别分布 + 错例标记。

用法：
    python src/tsne_features.py --ckpt outputs_v5/best_model.pth --split val --n 1000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, Dataset

from evaluate import HoldoutDataset, load_checkpoint
from train import CLASS_NAMES, build_eval_transform

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = plt.get_cmap("tab10").colors


class ValDataset(Dataset):
    def __init__(self, root: Path, transform=None):
        self.root = root
        self.transform = transform
        self.items = []
        for cls_idx, cls in enumerate(CLASS_NAMES):
            for p in sorted((root / cls).glob("*.png")):
                self.items.append((p, cls_idx))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        img = Image.open(p).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, y, p.name


@torch.no_grad()
def extract(model, loader, device):
    feats, labels, preds, names = [], [], [], []
    for x, y, fn in loader:
        x = x.to(device)
        h = model.conv0(x)
        h = model.group1(h)
        h = model.group2(h)
        h = model.group3(h)
        h = torch.relu(model.bn(h))
        h = torch.nn.functional.adaptive_avg_pool2d(h, 1).flatten(1)
        feats.append(h.cpu().numpy())
        logits = model.fc(h)
        preds.append(logits.argmax(1).cpu().numpy())
        labels.append(y.numpy())
        names.extend(fn)
    return np.concatenate(feats), np.concatenate(labels), np.concatenate(preds), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs_v5/best_model.pth")
    ap.add_argument("--split", choices=["val", "holdout"], default="val")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--holdout-npz", default="data/raw/test_holdout.npz")
    ap.add_argument("--out-dir", default="outputs_tsne")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = root / args.out_dir
    out.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(root / args.ckpt, device)
    tf = build_eval_transform()

    if args.split == "val":
        ds = ValDataset(root / "data" / "cifar10_full" / "val", tf)
    else:
        ds = HoldoutDataset(root / args.holdout_npz, tf)
        idx = np.random.RandomState(42).choice(len(ds), size=min(args.n, len(ds)), replace=False)
        ds = torch.utils.data.Subset(ds, idx)

    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=2)
    feats, labels, preds, _ = extract(model, loader, device)
    acc = float((preds == labels).mean())
    print(f"特征 {feats.shape}，该子集准确率 {acc * 100:.2f}%")

    emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=42, max_iter=1000).fit_transform(feats)
    np.savez(out / f"tsne_{args.split}.npz", emb=emb, labels=labels, preds=preds)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    wrong = preds != labels
    for i, name in enumerate(CLASS_NAMES):
        m = (labels == i) & ~wrong
        ax.scatter(emb[m, 0], emb[m, 1], s=8, color=COLORS[i], label=name, alpha=0.75, linewidths=0)
    ax.scatter(emb[wrong, 0], emb[wrong, 1], s=26, facecolors="none", edgecolors="black", linewidths=0.8, label=f"错分 ({wrong.sum()})")
    ax.legend(markerscale=2.4, fontsize=8, loc="best", ncol=2, frameon=False)
    ax.set_title(f"t-SNE（倒数第二层特征，{len(labels)} 张，准确率 {acc * 100:.2f}%）")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    path = out / f"tsne_{args.split}.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"已保存 {path}")


if __name__ == "__main__":
    main()