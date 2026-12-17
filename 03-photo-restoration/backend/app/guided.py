"""fast guided filter：系数在低分辨率算，上采样后在高分辨率引导图上应用。

为什么不能"先把 ab 双线性放大再用 L_h 滤波"：那样 ab 的边缘已经被插值糊掉，
滤波只是在糊掉的图上做保边平滑，救不回来。

为什么 I_l 必须是 I_h_smooth 的下采样：a、b 是 I 的线性系数，
若 I_l 来自另一张独立平滑图，系数与最终引导图不匹配，边缘会出现光晕。
"""
from __future__ import annotations

import numpy as np


def _box(img: np.ndarray, r: int) -> np.ndarray:
    import cv2

    k = 2 * r + 1
    return cv2.boxFilter(img, ddepth=-1, ksize=(k, k), normalize=True, borderType=cv2.BORDER_REFLECT)


def fast_guided_filter(
    guide_h: np.ndarray,
    p_low: np.ndarray,
    radius: int = 16,
    eps: float = 1e-4,
) -> np.ndarray:
    """guide_h: (H,W) 平滑后的高分辨率引导图（L*，0..100）。
    p_low: (h,w) 低分辨率待上采样通道（ab 的单个通道）。
    返回 (H,W) 高分辨率通道。
    """
    import cv2

    guide_h = guide_h.astype(np.float32)
    p_low = p_low.astype(np.float32)
    h, w = p_low.shape
    scale = guide_h.shape[1] / float(w)

    g = guide_h / 100.0  # 归一化，使 eps 与亮度量纲无关
    # 关键：低分辨率引导图必须由高分辨率引导图下采样得到
    i_l = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)

    r_l = max(1, int(round(radius * h / guide_h.shape[0])))
    m_i = _box(i_l, r_l)
    m_p = _box(p_low, r_l)
    cov = _box(i_l * p_low, r_l) - m_i * m_p
    var = _box(i_l * i_l, r_l) - m_i * m_i
    a = cov / (var + eps)
    b = m_p - a * m_i

    a_h = cv2.resize(a, (guide_h.shape[1], guide_h.shape[0]), interpolation=cv2.INTER_LINEAR)
    b_h = cv2.resize(b, (guide_h.shape[1], guide_h.shape[0]), interpolation=cv2.INTER_LINEAR)
    return (a_h * g + b_h).astype(np.float32), scale


def guided_upsample_ab(
    L_h: np.ndarray,
    ab_low: np.ndarray,
    radius: int = 16,
    eps: float = 1e-4,
    smooth_sigma: float | None = None,
) -> np.ndarray:
    """ab_low: (h,w,2) -> (H,W,2)。引导图先做双边/高斯平滑，避免纹理把色度带出彩噪。"""
    import cv2

    if smooth_sigma is None:
        smooth_sigma = max(1.0, 1.5 * L_h.shape[1] / max(ab_low.shape[1], 1) / 4.0)
    guide = cv2.GaussianBlur(L_h.astype(np.float32), (0, 0), smooth_sigma)
    out = []
    for c in range(ab_low.shape[-1]):
        ch, _ = fast_guided_filter(guide, ab_low[..., c], radius=radius, eps=eps)
        out.append(ch)
    return np.stack(out, axis=-1).astype(np.float32)