"""绘制 ConvNeXt-T 与 ResNet50 的训练曲线对比图。"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

cnt = json.load(open(os.path.join(ROOT, "outputs_cnt", "convnext_tiny", "history.json"), encoding="utf-8"))
r50 = json.load(open(os.path.join(ROOT, "outputs_v2", "resnet50", "history.json"), encoding="utf-8"))

fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

ax = axes[0, 0]
ax.plot([h["epoch"] for h in cnt], [h["train_loss"] for h in cnt], label="ConvNeXt-T train", color="#1f77b4")
ax.plot([h["epoch"] for h in cnt], [h["val_loss"] for h in cnt], label="ConvNeXt-T val", color="#1f77b4", linestyle="--")
ax.plot([h["epoch"] for h in r50], [h["train_loss"] for h in r50], label="ResNet50 train", color="#d62728", alpha=.7)
ax.plot([h["epoch"] for h in r50], [h["val_loss"] for h in r50], label="ResNet50 val", color="#d62728", linestyle="--", alpha=.7)
ax.set_title("损失曲线（Loss）"); ax.set_xlabel("epoch"); ax.set_ylabel("loss")
ax.legend(fontsize=8); ax.grid(alpha=.3)

ax = axes[0, 1]
ax.plot([h["epoch"] for h in cnt], [h["val_acc"] * 100 for h in cnt], label="ConvNeXt-T val (raw)", color="#1f77b4")
ax.plot([h["epoch"] for h in cnt], [h["ema_val_acc"] * 100 for h in cnt], label="ConvNeXt-T val (EMA)", color="#1f77b4", linestyle=":")
ax.plot([h["epoch"] for h in r50], [h["val_acc"] * 100 for h in r50], label="ResNet50 val (raw)", color="#d62728", alpha=.7)
ax.axhline(90, color="g", linestyle="--", linewidth=1, label="90% 目标")
ax.axhline(99, color="k", linestyle=":", linewidth=1, label="99% 参考")
ax.set_title("验证集准确率"); ax.set_xlabel("epoch"); ax.set_ylabel("accuracy (%)")
ax.legend(fontsize=8); ax.grid(alpha=.3)

ax = axes[1, 0]
ax.plot([h["epoch"] for h in cnt], [h["train_acc"] * 100 for h in cnt], label="ConvNeXt-T train", color="#1f77b4")
ax.plot([h["epoch"] for h in r50], [h["train_acc"] * 100 for h in r50], label="ResNet50 train", color="#d62728", alpha=.7)
ax.set_title("训练集准确率（注意：训练侧用了强增强）"); ax.set_xlabel("epoch"); ax.set_ylabel("accuracy (%)")
ax.legend(fontsize=8); ax.grid(alpha=.3)

ax = axes[1, 1]
ax.plot([h["epoch"] for h in cnt], [h["lr"] for h in cnt], label="ConvNeXt-T lr", color="#1f77b4")
ax.plot([h["epoch"] for h in r50], [h["lr"] for h in r50], label="ResNet50 lr", color="#d62728", alpha=.7)
ax.set_title("学习率（warmup + cosine）"); ax.set_xlabel("epoch"); ax.set_ylabel("lr")
ax.legend(fontsize=8); ax.grid(alpha=.3)

fig.suptitle("CIFAR-10 子集：训练曲线对比（ConvNeXt-T vs ResNet50）", fontsize=13)
fig.tight_layout()
out = os.path.join(ROOT, "outputs", "compare_curves.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=160)
print("saved", out)

best = max(cnt, key=lambda h: h["ema_val_acc"])
print("best epoch", best["epoch"], "ema", best["ema_val_acc"], "raw", best["val_acc"])
