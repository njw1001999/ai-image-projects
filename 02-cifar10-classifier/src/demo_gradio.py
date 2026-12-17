"""Gradio 演示：上传图片 → Top-5 概率 + Grad-CAM 热力图。

用法：
    python src/demo_gradio.py --ckpt outputs_v5/best_model.pth
然后浏览器打开 http://127.0.0.1:7860
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

from evaluate import load_checkpoint
from train import CIFAR_MEAN, CIFAR_STD, CLASS_NAMES

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


class GradCAM:
    """对最后一组卷积的输出做 Grad-CAM。"""

    def __init__(self, model, layer):
        self.model = model
        self.acts = None
        self.grads = None
        layer.register_forward_hook(self._fwd)
        layer.register_full_backward_hook(self._bwd)

    def _fwd(self, _m, _i, out):
        self.acts = out.detach()

    def _bwd(self, _m, _gi, go):
        self.grads = go[0].detach()

    def __call__(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        logits[0, class_idx].backward()
        weights = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)
        cam = cam[0, 0].cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="outputs_v5/best_model.pth")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    return p.parse_args()


def build_app(ckpt_path: Path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(ckpt_path, device)
    cam = GradCAM(model, model.group3[-1].conv2)

    tf = transforms.Compose([
        transforms.Resize(32, antialias=True),
        transforms.CenterCrop(32),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])

    def predict(img: Image.Image):
        if img is None:
            return {}, None, "请上传一张图片"
        img = img.convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        with torch.enable_grad():
            logits = model(x)
        probs = torch.softmax(logits.detach().float(), 1)[0].cpu().numpy()
        top = probs.argsort()[::-1][:5]
        label = {CLASS_NAMES[i]: float(probs[i]) for i in top}

        cam_map = cam(x, int(top[0]))
        base = np.array(img.resize((160, 160), Image.BICUBIC), dtype=np.float32) / 255.0
        heat = plt.get_cmap("jet")(cam_map)[..., :3]
        heat = np.array(Image.fromarray((heat * 255).astype(np.uint8)).resize((160, 160), Image.BICUBIC), dtype=np.float32) / 255.0
        overlay = np.clip(0.55 * base + 0.45 * heat, 0, 1)

        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        ax.imshow(overlay)
        ax.axis("off")
        ax.set_title(f"Grad-CAM：{CLASS_NAMES[top[0]]} {probs[top[0]] * 100:.1f}%", fontsize=10)
        fig.tight_layout()

        top1 = f"**{CLASS_NAMES[top[0]]}**（{probs[top[0]] * 100:.2f}%）"
        return label, np.array(Image.fromarray((overlay * 255).astype(np.uint8))), top1

    examples = []
    val_dir = ckpt_path.parents[1] / "data" / "cifar10_full" / "val"
    for cls in ("cat", "dog", "bird", "airplane", "ship", "automobile"):
        cand = sorted((val_dir / cls).glob("*.png"))[:1]
        examples.extend(str(p) for p in cand)

    with gr.Blocks(title="CIFAR-10 分类演示") as demo:
        gr.Markdown("## CIFAR-10 图像分类演示\n上传任意图片，输出 Top-5 概率与 Grad-CAM 热力图（模型：WideResNet，50k 全量训练）")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="输入图片")
                btn = gr.Button("开始分类", variant="primary")
                gr.Examples(examples=examples, inputs=image)
            with gr.Column():
                top1 = gr.Markdown("等待输入…")
                label = gr.Label(num_top_classes=5, label="Top-5 概率")
                cam_out = gr.Image(label="Grad-CAM 热力图", type="numpy")
        btn.click(predict, inputs=image, outputs=[label, cam_out, top1])
        image.change(predict, inputs=image, outputs=[label, cam_out, top1])
    return demo


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    demo = build_app(root / args.ckpt)
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()