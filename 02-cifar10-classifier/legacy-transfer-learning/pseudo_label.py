"""用已训练模型给 4 万无标签图打伪标签，构建伪标签训练包 data/cifar10_pseudo/。

用法:
  python pseudo_label.py --ckpt outputs_cnt/convnext_tiny/best.pt --conf 0.95
"""
import argparse
import csv
import os
import shutil

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from train import MEAN, STD, build_model

ROOT = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--npy", default=os.path.join(ROOT, "data", "extra_unlabeled.npy"))
    ap.add_argument("--conf", type=float, default=0.95)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "cifar10_pseudo"))
    ap.add_argument("--src", default=os.path.join(ROOT, "data", "cifar10_subset"))
    args = ap.parse_args()

    device = "cuda"
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model"], 10)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    data = np.load(args.npy)  # N x 3072 uint8
    n = len(data)
    tf = transforms.Compose([
        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    probs = np.zeros((n, 10), dtype=np.float32)
    bs = 128
    with torch.no_grad():
        for i in range(0, n, bs):
            arr = data[i:i + bs].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            imgs = torch.stack([tf(Image.fromarray(a, "RGB")) for a in arr]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(imgs)
            probs[i:i + bs] = F.softmax(logits.float(), 1).cpu().numpy()
            if i % 1280 == 0:
                print("predict", i, "/", n)
    np.save(os.path.join(ROOT, "data", "extra_probs.npy"), probs)

    pred = probs.argmax(1)
    conf = probs.max(1)
    keep = conf >= args.conf
    print(f"kept {keep.sum()} / {n} ({keep.mean():.2%}), mean conf {conf[keep].mean():.3f}")

    out = args.out
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "train", "pseudo"), exist_ok=True)
    rows = []

    # 复制真实训练/验证图，以及 CSV
    with open(os.path.join(args.src, "labels.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            src_path = os.path.join(args.src, r["filepath"].replace("\\", "/"))
            rel = r["filepath"].replace("\\", "/")
            dst_path = os.path.join(out, rel)
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)
            shutil.copyfile(src_path, dst_path)
            rows.append([r["split"], rel, r["label"], r["class_name"]])

    # 写伪标签图
    for j, idx in enumerate(np.flatnonzero(keep)):
        arr = data[idx].reshape(3, 32, 32).transpose(1, 2, 0)
        c = int(pred[idx])
        rel = f"train/pseudo/{CLASSES[c]}_{j:05d}.png"
        Image.fromarray(arr, "RGB").save(os.path.join(out, rel))
        rows.append(["train", rel, c, CLASSES[c]])

    with open(os.path.join(out, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "filepath", "label", "class_name"])
        w.writerows(rows)
    shutil.copyfile(os.path.join(args.src, "class_names.txt"), os.path.join(out, "class_names.txt"))
    print("pseudo package ready:", out, "train rows:", sum(1 for r in rows if r[0] == "train"))


if __name__ == "__main__":
    main()
