"""测试同一模型在不同推理分辨率下的准确率（判断高分辨率是否需要重训）。"""
import argparse
import os

import torch
from torch.utils.data import DataLoader

from train import CsvImageDataset, build_model, build_transforms, evaluate

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "cifar10_subset"))
    ap.add_argument("--sizes", type=int, nargs="+", default=[224, 256, 288, 320])
    args = ap.parse_args()

    device = "cuda"
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model"], 10)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    model = model.to(memory_format=torch.channels_last)
    criterion = torch.nn.CrossEntropyLoss()

    for size in args.sizes:
        _, tf = build_transforms(size)
        ds = CsvImageDataset(os.path.join(args.data, "labels.csv"), "val", args.data, tf)
        loader = DataLoader(ds, batch_size=128, num_workers=4, pin_memory=True)
        loss, acc, _, _ = evaluate(model, loader, criterion, device)
        print(f"size {size}: acc {acc:.4f} loss {loss:.4f}")


if __name__ == "__main__":
    main()
