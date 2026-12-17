"""快速冒烟测试：数据管线 + GPU 训练速度。"""
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from train import CsvImageDataset, build_transforms

ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    data = os.path.join(ROOT, "data", "cifar10_subset")
    tr_tf, va_tf = build_transforms(224)
    tr = CsvImageDataset(os.path.join(data, "labels.csv"), "train", data, tr_tf)
    va = CsvImageDataset(os.path.join(data, "labels.csv"), "val", data, va_tf)
    print("train", len(tr), "val", len(va))

    loader = DataLoader(tr, batch_size=64, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    t = time.time()
    x, y = next(iter(loader))
    print("batch", x.shape, y.shape, "load", round(time.time() - t, 2))

    model = models.resnet50(weights=None, num_classes=10).cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    crit = nn.CrossEntropyLoss()
    x = x.cuda(non_blocking=True)
    y = y.cuda(non_blocking=True)
    for _ in range(2):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = crit(model(x.to(memory_format=torch.channels_last)), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(5):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = crit(model(x.to(memory_format=torch.channels_last)), y)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    per_step = (time.time() - t) / 5
    print("resnet50 224 bs64 step:", round(per_step, 3), "s -> epoch",
          round(per_step * 156 / 60, 2), "min")
    print("max mem GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))


if __name__ == "__main__":
    main()
