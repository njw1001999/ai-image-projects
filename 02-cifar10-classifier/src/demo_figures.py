"""生成演示用 Grad-CAM 案例图（v4 模型，课程口径）。"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from demo_gradio import GradCAM  # noqa: E402
from evaluate import load_checkpoint  # noqa: E402
from train import CIFAR_MEAN, CIFAR_STD, CLASS_NAMES  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main() -> None:
    out = ROOT / "outputs_demo"
    out.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(ROOT / "outputs_v4" / "best_model.pth", device)
    cam = GradCAM(model, model.group3[-1].conv2)
    tf = transforms.Compose([
        transforms.Resize(32, antialias=True),
        transforms.CenterCrop(32),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])

    cases = [
        ("cat", "val_cat_0005.png", "正确：cat 92.2%", "demo_cat_correct.png"),
        ("cat", "val_cat_0000.png", "真实错例：cat → dog（77.8%）", "demo_cat_error.png"),
        ("bird", "val_bird_0049.png", "真实错例：bird → frog（73.1%）", "demo_bird_frog.png"),
    ]
    val = ROOT / "data" / "cifar10_subset" / "val"

    for cls, name, title, fname in cases:
        img = Image.open(val / cls / name).convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        with torch.enable_grad():
            logits = model(x)
        probs = torch.softmax(logits.detach().float(), 1)[0].cpu().numpy()
        top = probs.argsort()[::-1][:5]
        cam_map = cam(x, int(top[0]))

        base = np.array(img.resize((160, 160), Image.BICUBIC), dtype=np.float32) / 255
        heat = plt.get_cmap("jet")(cam_map)[..., :3]
        heat = np.array(
            Image.fromarray((heat * 255).astype(np.uint8)).resize((160, 160), Image.BICUBIC),
            dtype=np.float32,
        ) / 255
        over = np.clip(0.55 * base + 0.45 * heat, 0, 1)

        fig, axes = plt.subplots(1, 3, figsize=(9, 3.0), gridspec_kw={"width_ratios": [1, 1, 1.5]})
        axes[0].imshow(np.array(img.resize((160, 160), Image.NEAREST)))
        axes[0].set_title("输入 32×32", fontsize=9)
        axes[0].axis("off")
        axes[1].imshow(over)
        axes[1].set_title("Grad-CAM", fontsize=9)
        axes[1].axis("off")
        names = [CLASS_NAMES[i] for i in top]
        vals = [probs[i] * 100 for i in top]
        bars = axes[2].barh(names[::-1], vals[::-1], color="#4C72B0")
        axes[2].set_xlim(0, 100)
        axes[2].set_xlabel("概率 (%)", fontsize=8)
        axes[2].tick_params(labelsize=8)
        for b, v in zip(bars, vals[::-1]):
            axes[2].text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.1f}", va="center", fontsize=7)
        axes[2].set_title("Top-5", fontsize=9)
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=170)
        plt.close(fig)
        print(fname, {n: round(v, 1) for n, v in zip(names, vals)})


if __name__ == "__main__":
    main()