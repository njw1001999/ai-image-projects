"""评测指标：PSNR / SSIM / ΔE00 / LPIPS(可选) / 色彩丰富度。"""
from __future__ import annotations

import numpy as np

from .lab import rgb_to_lab


def psnr(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(data_range ** 2 / mse))


def _gaussian_kernel(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    x = np.arange(size) - size // 2
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def ssim(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    """逐通道 SSIM（高斯窗 11x11, sigma=1.5），返回通道均值。"""
    import cv2

    k = _gaussian_kernel(11, 1.5)
    win = np.outer(k, k)[..., None]
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    if a.ndim == 2:
        a, b = a[..., None], b[..., None]
    mu_a = cv2.filter2D(a, -1, win)
    mu_b = cv2.filter2D(b, -1, win)
    mu_aa, mu_bb = mu_a * mu_a, mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_aa = cv2.filter2D(a * a, -1, win) - mu_aa
    sig_bb = cv2.filter2D(b * b, -1, win) - mu_bb
    sig_ab = cv2.filter2D(a * b, -1, win) - mu_ab
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * mu_ab + c1) * (2 * sig_ab + c2)) / ((mu_aa + mu_bb + c1) * (sig_aa + sig_bb + c2))
    return float(s.mean())


def delta_e_00(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000，输入为 LAB 数组 (H,W,3)。"""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cm = (C1 + C2) / 2.0
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7 + 1e-12)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    h1p = np.where((C1p == 0), 0, h1p)
    h2p = np.where((C2p == 0), 0, h2p)

    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180, dhp - 360, dhp)
    dhp = np.where(dhp < -180, dhp + 360, dhp)
    dhp = np.where(C1p * C2p == 0, 0, dhp)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2)

    Lpm = (L1 + L2) / 2
    Cpm = (C1p + C2p) / 2
    hsum = h1p + h2p
    hpm = np.where(np.abs(h1p - h2p) <= 180, hsum / 2, np.where(hsum < 360, (hsum + 360) / 2, (hsum - 360) / 2))
    hpm = np.where(C1p * C2p == 0, hsum, hpm)

    T = (1 - 0.17 * np.cos(np.radians(hpm - 30)) + 0.24 * np.cos(np.radians(2 * hpm))
         + 0.32 * np.cos(np.radians(3 * hpm + 6)) - 0.20 * np.cos(np.radians(4 * hpm - 63)))
    dtheta = 30 * np.exp(-(((hpm - 275) / 25) ** 2))
    RC = 2 * np.sqrt(Cpm ** 7 / (Cpm ** 7 + 25.0 ** 7 + 1e-12))
    SL = 1 + 0.015 * (Lpm - 50) ** 2 / np.sqrt(20 + (Lpm - 50) ** 2)
    SC = 1 + 0.045 * Cpm
    SH = 1 + 0.015 * Cpm * T
    RT = -np.sin(np.radians(2 * dtheta)) * RC
    dE = np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2
                 + RT * (dCp / SC) * (dHp / SH))
    return dE.astype(np.float32)


def delta_e00_rgb(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return delta_e_00(rgb_to_lab(a), rgb_to_lab(b))


def colorfulness(rgb: np.ndarray) -> float:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))


def lpips(a: np.ndarray, b: np.ndarray) -> float | None:
    """需要 torch + lpips 包，未安装时返回 None，不伪造数值。"""
    try:
        import lpips  # type: ignore
        import torch
    except Exception:  # noqa: BLE001
        return None
    model = lpips.LPIPS(net="alex", verbose=False)
    ta = torch.from_numpy(a).permute(2, 0, 1)[None] * 2 - 1
    tb = torch.from_numpy(b).permute(2, 0, 1)[None] * 2 - 1
    with torch.no_grad():
        return float(model(ta, tb).item())