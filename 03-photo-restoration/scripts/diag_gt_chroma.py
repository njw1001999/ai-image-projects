"""GT 色度真实性核对：procedural_gt 是不是把颜色做过头了？

对照三组：
  A. 合成 GT（eval.procedural_gt，480x360 / 500x360）—— 之前所有消融的裁判
  B. 6 张真实彩色照片（data/demo/ref_color，户外/人像/街景）—— 自然色度分布参照
  C. Vilma 真实老照片的最终上色结果 + 手工框选的已知材质锚点（皮肤/头发/皮草/背景）

看三列：色度 C 的 p50/p90、C>40 的占比、以及 a/b 的均值。
C>40 是"高饱和"的粗线（真人照片里通常是红衣/花朵这类少量像素）。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "eval"))

import cv2
import numpy as np

from app.lab import rgb_to_lab

# Vilma 最终图（1400x1844）上手工框选的已知材质（比例坐标 x0,x1,y0,y1）
VILMA_ANCHORS = {
    "skin_cheek":   (0.350, 0.400, 0.235, 0.275),
    "skin_forehead":(0.440, 0.500, 0.100, 0.130),
    "hair_top":     (0.420, 0.500, 0.025, 0.070),
    "fur_bright":   (0.620, 0.720, 0.420, 0.480),
    "fur_shadow":   (0.240, 0.320, 0.500, 0.580),
    "bg_dark_left": (0.030, 0.100, 0.120, 0.220),
    "right_wall":   (0.900, 0.970, 0.100, 0.200),
    "green_corner": (0.900, 0.970, 0.800, 0.920),
}


def stats(rgb: np.ndarray) -> dict:
    lab = rgb_to_lab(rgb.astype(np.float32))
    a, b = lab[..., 1], lab[..., 2]
    C = np.hypot(a, b)
    return {"c50": round(float(np.percentile(C, 50)), 1),
            "c90": round(float(np.percentile(C, 90)), 1),
            "c_mean": round(float(C.mean()), 1),
            "gt40": round(float((C > 40).mean()) * 100, 1),
            "gt60": round(float((C > 60).mean()) * 100, 1),
            "a_mean": round(float(a.mean()), 1),
            "b_mean": round(float(b.mean()), 1)}


def main():
    from run_eval import procedural_gt

    print(f"{'source':<26}{'c50':>6}{'c90':>6}{'c_mean':>7}{'C>40%':>7}{'C>60%':>7}{'a_mean':>7}{'b_mean':>7}")
    for name, gt in (("procedural_gt 480x360", procedural_gt(480, 360)),
                     ("procedural_gt 500x360", procedural_gt(500, 360))):
        s = stats(gt); print(f"{name:<26}{s['c50']:>6}{s['c90']:>6}{s['c_mean']:>7}{s['gt40']:>7}{s['gt60']:>7}{s['a_mean']:>7}{s['b_mean']:>7}")

    refs = sorted((ROOT / "data/demo/ref_color").glob("*.jpg"))
    rstats = []
    for p in refs:
        bgr = cv2.imread(str(p))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        s = stats(rgb); rstats.append(s)
        print(f"{p.stem:<26}{s['c50']:>6}{s['c90']:>6}{s['c_mean']:>7}{s['gt40']:>7}{s['gt60']:>7}{s['a_mean']:>7}{s['b_mean']:>7}")
    if rstats:
        print(f"{'  real-photo mean':<26}" + "".join(f"{np.mean([r[k] for r in rstats]):>7.1f}" if k in ("c50", "c90", "c_mean", "gt40", "gt60") else f"{np.mean([r[k] for r in rstats]):>7.1f}" for k in ("c50", "c90", "c_mean", "gt40", "gt60", "a_mean", "b_mean")))

    vil = ROOT / "demo_web" / "after.png"
    if vil.exists():
        bgr = cv2.imread(str(vil)); rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        s = stats(rgb); print(f"{'vilma final (colorized)':<26}{s['c50']:>6}{s['c90']:>6}{s['c_mean']:>7}{s['gt40']:>7}{s['gt60']:>7}{s['a_mean']:>7}{s['b_mean']:>7}")
        H, W = rgb.shape[:2]; lab = rgb_to_lab(rgb)
        print("\n Vilma 手工锚点 (a, b, C):")
        for name, (x0, x1, y0, y1) in VILMA_ANCHORS.items():
            a = float(lab[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W), 1].mean())
            b = float(lab[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W), 2].mean())
            print(f"   {name:<16} a={a:6.1f}  b={b:6.1f}  C={np.hypot(a, b):5.1f}")

    # 若把 procedural_gt 的 ab 线性缩到真实照片的中位色度，缩放系数是多少
    for i, gt in enumerate((procedural_gt(480, 360), procedural_gt(500, 360))):
        C = np.hypot(rgb_to_lab(gt)[..., 1], rgb_to_lab(gt)[..., 2])
        print(f"synthetic_{i}: chroma p50={np.percentile(C, 50):.1f} -> 缩到 22 需要 ×{22.0 / np.percentile(C, 50):.2f}")


if __name__ == "__main__":
    main()