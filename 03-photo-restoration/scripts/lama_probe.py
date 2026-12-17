"""LaMa vs OpenCV TELEA：掩码内重建质量对比（GPU 镜像到位后跑这一支）。

CPU 上的 torchscript LaMa 会输出饱和（掩码内均值 255.39），已经被 `_healthy()`
兜到 TELEA 了。继续在 CPU 上调参收益很低，所以把判定留成一组可复现的数字：
在**同一张图、同一份掩码**上分别跑 LaMa 与 TELEA/NS，只统计掩码内像素的
PSNR / SSIM / ΔE₀₀，谁好用谁。

用法：
  PHOTO_REAL=1 python scripts/lama_probe.py data/demo/web/vilma.jpg
  PHOTO_REAL=1 python scripts/lama_probe.py data/demo/web/vilma.jpg --out eval/results/lama.json

没有 GPU 也能跑：LaMa 走了 fallback 时，输出里 `fallback: true`，
说明这一行其实是 TELEA 的数字，别当成 LaMa 的成绩写进论文。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.lab import rgb_to_lab  # noqa: E402


def _metrics(gt: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> dict:
    """只统计掩码内：PSNR 逐像素、SSIM 取掩码外接框、ΔE₀₀ 掩码均值。

    掩码外接框是粗的，但对"同一张图两种方法比大小"足够——两个方法用的是同一块。
    """
    from app.metrics import delta_e_00, ssim

    m = mask.astype(bool)
    if m.sum() == 0:
        return {}
    psnr = float(cv2.PSNR((np.clip(pred, 0, 1) * 255).astype(np.uint8)[m],
                          (np.clip(gt, 0, 1) * 255).astype(np.uint8)[m]))
    ys, xs = np.nonzero(m)
    y0, y1 = max(0, ys.min() - 8), min(gt.shape[0], ys.max() + 9)
    x0, x1 = max(0, xs.min() - 8), min(gt.shape[1], xs.max() + 9)
    s = ssim(np.clip(gt[y0:y1, x0:x1], 0, 1), np.clip(pred[y0:y1, x0:x1], 0, 1))
    d = delta_e_00(rgb_to_lab(gt), rgb_to_lab(pred))
    return {"psnr": round(psnr, 2), "ssim_box": round(float(s), 4),
            "de00_mask": round(float(d[m].mean()), 2)}


def make_mask(h: int, w: int) -> np.ndarray:
    """细长划痕 + 一处几何破损：老照片最常见的两种损伤。"""
    m = np.zeros((h, w), np.uint8)
    rng = np.random.RandomState(7)
    for _ in range(6):
        x0, y0 = rng.randint(0, w), rng.randint(0, h)
        x1 = int(np.clip(x0 + rng.randint(-w // 3, w // 3), 0, w - 1))
        y1 = int(np.clip(y0 + rng.randint(-h // 4, h // 4), 0, h - 1))
        cv2.line(m, (x0, y0), (x1, y1), 255, 2)
    cv2.circle(m, (int(w * 0.72), int(h * 0.22)), max(6, min(h, w) // 22), 255, -1)
    return cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1)


def make_mask_large(h: int, w: int) -> np.ndarray:
    """大面积破损：两块矩形拼到约 40% 掩码——GPU 复验只补这一组。

    CPU 上细划痕 LaMa 已经健康（34.36 dB，见 lama.json）；剩下没关掉的硬件风险
    只有"掩码很大时 GPU 版 LaMa 是否还正常、比 TELEA 好多少"。
    """
    m = np.zeros((h, w), np.uint8)
    m[:int(h * 0.50), :int(w * 0.60)] = 255           # 30%
    y0 = int(h * 0.62)
    m[y0:y0 + int(h * 0.20), int(w * 0.25):int(w * 0.25) + int(w * 0.50)] = 255   # +10%
    return m


def degrade(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """把掩码区涂成脏白（模拟划痕/污渍），修复器的任务就是把 GT 还原回来。"""
    out = img.copy()
    out[mask > 0] = np.array([0.86, 0.85, 0.82], np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--max-side", type=int, default=900)
    ap.add_argument("--out", default="")
    ap.add_argument("--big", action="store_true",
                    help="用 ~40%% 的大面积掩码（GPU 复验组）；默认是细划痕掩码 ~1.6%%")
    ap.add_argument("--out-png", default="", help="把 degrade/LaMa 输出并排存一张图做留档")
    args = ap.parse_args()

    src = Path(args.image)
    bgr = cv2.imread(str(src))
    if bgr is None:
        raise SystemExit(f"读不到图: {src}")
    h, w = bgr.shape[:2]
    k = min(1.0, args.max_side / max(h, w))
    if k < 1.0:
        bgr = cv2.resize(bgr, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    gt = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    h, w = gt.shape[:2]

    mask = make_mask_large(h, w) if args.big else make_mask(h, w)
    broken = degrade(gt, mask)

    rows = []
    preds = {"broken": broken}
    # OpenCV 两种经典修补：CPU 上的基线
    for name, flag in (("telea", cv2.INPAINT_TELEA), ("ns", cv2.INPAINT_NS)):
        fixed = cv2.inpaint((broken * 255).astype(np.uint8), mask, 3, flag)
        pred = fixed.astype(np.float32) / 255.0
        preds[name] = pred
        rows.append({"method": name, "fallback": False, **_metrics(gt, pred, mask)})

    # LaMa：只在 real 模式下有意义；走了 fallback 就照实写出来
    os.environ.setdefault("PHOTO_REAL", "1")
    from app.adapters import LamaAdapter  # 直接构造：build_adapters 会顺带加载另外三个模型

    ad = LamaAdapter({}, ROOT / "weights")
    pred = ad.run(broken, mask)
    preds["lama"] = pred
    fell_back = bool(getattr(ad, "last_fallback", False))
    rows.append({"method": f"lama({ad.info.version})", "fallback": fell_back,
                 "device": ("cuda" if __import__("torch").cuda.is_available() else "cpu"),
                 **_metrics(gt, pred, mask)})
    if args.out_png:
        import numpy as _np
        panels = [_np.clip(preds[k], 0, 1) for k in ("broken", "telea", "lama")]
        canvas = _np.concatenate([cv2.copyMakeBorder(
            (p * 255).astype(_np.uint8)[..., ::-1], 26, 4, 4, 4, cv2.BORDER_CONSTANT,
            value=(30, 30, 30)) for p in panels], axis=1)
        for i, k in enumerate(("broken", "telea", "lama")):
            cv2.putText(canvas, k, (i * (w + 8) + 8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (230, 230, 230), 1, cv2.LINE_AA)
        Path(args.out_png).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(args.out_png, canvas)
        print("[probe] wrote", args.out_png)

    print(f"\n{src.name}  {w}x{h}  掩码 {int((mask > 0).sum())} px "
          f"({(mask > 0).mean() * 100:.1f}%)")
    print(f"{'method':<26}{'PSNR':>8}{'SSIM':>9}{'dE00':>8}  note")
    for r in rows:
        note = "← 实际是 TELEA 输出，别当 LaMa 成绩" if r["fallback"] else ""
        print(f"{r['method']:<26}{r['psnr']:>8}{r['ssim_box']:>9}{r['de00_mask']:>8}  {note}")

    if any(r["fallback"] for r in rows):
        print("\n[提示] LaMa 在 CPU 上判定为不健康（NaN/黑白饱和/平坦/越界），"
              "本次数字来自 fallback。GPU 镜像起来后重跑本脚本再决定是否切回 LaMa。")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"image": str(src), "size": [w, h],
                                   "mask_frac": round(float((mask > 0).mean()), 4),
                                   "big_mask": bool(args.big), "rows": rows},
                                  ensure_ascii=False, indent=2), "utf-8")
        print(f"[probe] wrote {out}")


if __name__ == "__main__":
    main()