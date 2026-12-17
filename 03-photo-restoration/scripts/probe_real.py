"""真实模型探针：小图跑四个 adapter，打印形状/数值范围，核对通道顺序。

用法：PHOTO_REAL=1 .venv-real\\Scripts\\python.exe scripts\\probe_real.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.adapters import build_adapters  # noqa: E402
from app.lab import l_to_gray_srgb, rgb_to_l  # noqa: E402
from app.lab import imread_rgb, imwrite_rgb  # noqa: E402


def stats(name: str, arr: np.ndarray) -> None:
    print(f"{name}: shape={arr.shape} dtype={arr.dtype} min={arr.min():.3f} max={arr.max():.3f} mean={arr.mean():.3f}")


def main() -> None:
    img_path = ROOT / "data" / "demo" / "old.png"
    rgb = imread_rgb(img_path)
    h, w = rgb.shape[:2]
    s = 384.0 / max(h, w)
    if s < 1.0:
        import cv2

        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    print(f"probe input: {rgb.shape}")

    adapters = build_adapters(
        {"preprocess": {}, "inpaint": {}, "colorize": {"size": 256}, "sr": {"scale": 2, "tile": 256}, "face": {}},
        ROOT / "weights",
    )
    for k, a in adapters.items():
        print(f"adapter {k}: mode={a.info.mode} version={a.info.version} note={a.info.note!r} sha={a.info.weights_sha}")

    out_dir = ROOT / "demo" / "real_probe"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. LaMa：全零掩码直接返回；给一条横线做掩码
    mask = np.zeros(rgb.shape[:2], np.uint8)
    mask[rgb.shape[0] // 2 - 1: rgb.shape[0] // 2 + 1, :] = 255
    inp = adapters["inpaint"].run(rgb, mask)
    stats("inpaint", inp)
    imwrite_rgb(out_dir / "inpaint.png", np.clip(inp, 0, 1))

    # 2. DDColor：吃 L，出 ab
    L = rgb_to_l(inp)
    ab = adapters["colorize"].run(L)
    stats("colorize ab", ab)

    # 3. ESRGAN：只放大中性灰 sRGB
    gray = l_to_gray_srgb(L)
    up = adapters["sr"].run(gray, 2)
    stats("sr up", up)
    imwrite_rgb(out_dir / "sr.png", np.clip(up, 0, 1))

    # 4. GFPGAN：中心裁剪
    ch, cw = rgb.shape[:2]
    y0, x0 = (ch - 128) // 2, (cw - 128) // 2
    face = rgb[y0:y0 + 128, x0:x0 + 128]
    enh = adapters["face"].run(face)
    stats("face enh", enh)
    imwrite_rgb(out_dir / "face.png", np.clip(enh, 0, 1))

    print("probe done ->", out_dir)


if __name__ == "__main__":
    main()
