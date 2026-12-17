"""诊断：沿给定的直线测「脊线特征」，比较真裂纹与误检候选的区分度。

用法：python scripts/diag_crack_features.py
对若干 (图, 线段 p0->p1, 是否真裂纹) 输出：pass_ratio / longest_run / offset_rms /
contrast / sat / neighbor（平行邻线比例）。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.lab import imread_rgb, rgb_to_l  # noqa: E402


def features(rgb: np.ndarray, p0, p1, thr: float = 3.0, sym_min: float = 0.35, sat_max: float = 0.5):
    import cv2

    h, w = rgb.shape[:2]
    gray = np.clip(rgb_to_l(rgb) * 2.55, 0, 255).astype(np.float32)
    rgbm = rgb.max(-1)
    sat = (rgbm - rgb.min(-1)) / np.maximum(rgbm, 1e-3)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    top = gray - cv2.morphologyEx(gray.astype(np.uint8), cv2.MORPH_OPEN, k).astype(np.float32)

    p0 = np.array(p0, np.float32); p1 = np.array(p1, np.float32)
    d = p1 - p0; span = float(np.linalg.norm(d)); d /= span
    n = np.array([-d[1], d[0]], np.float32)
    ts = np.arange(4, span - 4, 2.0, dtype=np.float32)
    P = p0[None, :] + ts[:, None] * d[None, :]

    def samp(arr, x, y):
        return cv2.remap(arr.astype(np.float32), x.astype(np.float32).reshape(-1, 1),
                         y.astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).ravel()

    offs = np.arange(-3.5, 3.51, 0.5, dtype=np.float32)
    tp = np.stack([samp(top, P[:, 0] + o * n[0], P[:, 1] + o * n[1]) for o in offs], 1)
    peak_i = np.argmax(tp, 1)
    peak_off = offs[peak_i]
    xs = P[:, 0] + peak_off * n[0]; ys = P[:, 1] + peak_off * n[1]

    po = np.arange(-6.0, 6.01, 0.5, dtype=np.float32)
    prof = np.stack([samp(gray, xs + o * n[0], ys + o * n[1]) for o in po], 1)
    m = np.abs(po) <= 1.5
    pi = np.argmax(np.where(m[None, :], prof, -1e9), 1)
    rows = np.arange(len(ts))
    peak = prof[rows, pi]
    c_off = po[pi]

    def at(delta):
        idx = np.clip(np.round((c_off + delta + 6.0) / 0.5).astype(int), 0, len(po) - 1)
        return prof[rows, idx]

    cl = peak - at(-4); cr = peak - at(4)
    con = np.minimum(cl, cr); sym = con / np.maximum(np.maximum(cl, cr), 1e-3)
    sv = samp(sat, xs + c_off * n[0], ys + c_off * n[1])
    ok = (cl >= thr) & (cr >= thr) & (sym >= sym_min) & (sv <= sat_max)
    pass_ratio = float(ok.mean())
    # longest run
    best = cur = 0
    for v in ok:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    run_ratio = best / max(len(ok), 1)
    # offset linearity: 用通过的点拟合 o(t)，算残差
    o_all = peak_off + c_off  # 峰值相对原线的法向偏移
    if ok.sum() >= 5:
        A = np.stack([ts[ok], np.ones(int(ok.sum()))], 1)
        coef, *_ = np.linalg.lstsq(A, o_all[ok], rcond=None)
        res = o_all[ok] - A @ coef
        off_rms = float(np.sqrt(np.mean(res ** 2)))
    else:
        off_rms = 99.0
    # 平行邻线比例：法向 ±[12..44] 处是否还有脊
    nb = []
    for dd in list(range(12, 45, 4)) + list(range(-44, -11, 4)):
        v = samp(top, P[:, 0] + dd * n[0], P[:, 1] + dd * n[1])
        nb.append(v > 6.0)
    neighbor = float(np.mean(np.stack(nb, 1).any(1) if False else np.stack(nb, 1).mean()))
    return dict(pass_ratio=round(pass_ratio, 3), run_ratio=round(run_ratio, 3),
                off_rms=round(off_rms, 2), con=round(float(np.median(con[ok])) if ok.any() else 0, 1),
                sym=round(float(np.median(sym[ok])) if ok.any() else 0, 2),
                sat=round(float(sv.mean()), 2), neighbor=round(neighbor, 3), n=int(len(ts)))


CASES = [
    ("HP 真裂纹(直拟合)", "demo_higginson/before.png", [(35, 686), (482, 427)], True),
    ("HP 裂纹前半", "demo_higginson/before.png", [(35, 686), (300, 535)], True),
    ("HP 裂纹后半", "demo_higginson/before.png", [(300, 535), (482, 427)], True),
    ("vilma #0", "data/demo/web/vilma.jpg", [(14, 650), (15, 900)], False),
    ("vilma #1", "data/demo/web/vilma.jpg", [(45, 674), (50, 901)], False),
    ("vilma #2", "data/demo/web/vilma.jpg", [(35, 585), (48, 898)], False),
    ("vilma #3", "data/demo/web/vilma.jpg", [(652, 35), (37, 39)], False),
    ("vilma #4", "data/demo/web/vilma.jpg", [(544, 27), (561, 424)], False),
    ("t1 #0", "data/demo/web/t1.jpg", [(16, 41), (16, 758)], False),
    ("t1 #1", "data/demo/web/t1.jpg", [(218, 347), (200, 771)], False),
    ("c2 #1", "data/demo/ref_color/c2.jpg", [(197, 23), (534, 360)], False),
    ("c2 #0", "data/demo/ref_color/c2.jpg", [(278, 383), (484, 529)], False),
    ("c6 #0", "data/demo/ref_color/c6.jpg", [(221, 252), (222, 575)], False),
    ("c6 #3", "data/demo/ref_color/c6.jpg", [(147, 249), (131, 575)], False),
    ("school #0", "data/demo/crack/crack_school.jpg", [(22, 480), (304, 762)], True),
    ("school #1", "data/demo/crack/crack_school.jpg", [(382, 18), (574, 212)], True),
    ("plate #0", "data/demo/crack/crack_plate.jpg", [(974, 269), (886, 693)], False),
    ("paphian #0", "data/demo/crack/crack_paphian.jpg", [(711, 296), (707, 1080)], False),
    ("lindt 手画? n/a", "data/demo/crack/crack_lindt.jpg", [(500, 500), (770, 470)], True),
]


def main() -> None:
    for name, path, pts, truth in CASES:
        rgb = imread_rgb(ROOT / path)
        f = features(rgb, pts[0], pts[1])
        print(f"{name:<18} truth={str(truth):<5} " + " ".join(f"{k}={v}" for k, v in f.items()))


if __name__ == "__main__":
    main()