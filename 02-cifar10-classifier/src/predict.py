"""单张/多张图片推理：加载训练好的模型输出 Top-K 类别。

用法：
    python src/predict.py --image path/to/img.png --topk 3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image

from evaluate import load_checkpoint
from train import CLASS_NAMES, build_eval_transform


def main() -> None:
    parser = argparse.ArgumentParser(description="CIFAR-10 图片分类推理")
    parser.add_argument("--image", nargs="+", required=True, help="一张或多张图片路径")
    parser.add_argument("--ckpt", default="outputs/best_model.pth")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--tta", action="store_true", help="开启水平翻转 TTA")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(root / args.ckpt, device)
    tf = build_eval_transform()

    for img_path in args.image:
        img = Image.open(img_path).convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(x)
            if args.tta:
                logits = (logits + model(torch.flip(x, dims=[3]))) / 2.0
            probs = torch.softmax(logits.float(), dim=1).squeeze(0)

        topk = torch.topk(probs, k=min(args.topk, len(CLASS_NAMES)))
        print(f"\n{Path(img_path).name}")
        for p, idx in zip(topk.values.tolist(), topk.indices.tolist()):
            print(f"  {CLASS_NAMES[idx]:>10}: {p * 100:5.2f}%")


if __name__ == "__main__":
    main()