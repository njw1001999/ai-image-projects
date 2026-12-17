"""单一口径的 CIELAB(D65) 实现。

全链路只允许通过本模块做 sRGB <-> LAB 转换：
- cv2 的 Lab 是 uint8 编码（L in 0..255），skimage 是 L in 0..100，混用会让画面整体发灰且不报错。
- DDColor 官方仓库使用 skimage 口径，这里的常数与 skimage.color 保持一致。
所有函数输入输出均为 float32，RGB 取值 [0,1]，L 取值 [0,100]，a/b 取值约 [-128,127]。
"""
from __future__ import annotations

import numpy as np

_M_RGB2XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float32,
)
_M_XYZ2RGB = np.linalg.inv(_M_RGB2XYZ).astype(np.float32)
_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
_EPS = 216.0 / 24389.0
_KAPPA = 24389.0 / 27.0


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def _f(t: np.ndarray) -> np.ndarray:
    return np.where(t > _EPS, np.cbrt(t), (_KAPPA * t + 16.0) / 116.0)


def _f_inv(t: np.ndarray) -> np.ndarray:
    # 线性分支的斜率是 kappa/116 = 7.787，不是 kappa 本身（差 116 倍会让暗部整体压到 0）
    out = np.where(t > 6.0 / 29.0, t ** 3, (t - 16.0 / 116.0) / (_KAPPA / 116.0))
    return out


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """(H,W,3) sRGB [0,1] -> (H,W,3) LAB。"""
    lin = srgb_to_linear(rgb.astype(np.float32))
    xyz = lin @ _M_RGB2XYZ.T
    xyz = xyz / _WHITE
    f = _f(xyz)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    lab = lab.astype(np.float32)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    xyz = np.stack([_f_inv(fx), _f_inv(fy), _f_inv(fz)], axis=-1) * _WHITE
    lin = xyz @ _M_XYZ2RGB.T
    return np.clip(linear_to_srgb(lin), 0.0, 1.0).astype(np.float32)


def rgb_to_l(rgb: np.ndarray) -> np.ndarray:
    """只取 L*，避免为了拿亮度走两遍完整 LAB。"""
    lin = srgb_to_linear(rgb.astype(np.float32))
    y = lin @ _M_RGB2XYZ[1]  # Y 行是 [0.2126, 0.7152, 0.0722]，不是转置后的某一列
    return (116.0 * _f(y) - 16.0).astype(np.float32)


def l_to_gray_srgb(L: np.ndarray) -> np.ndarray:
    """L* -> 中性灰 sRGB（a=b=0）。喂 Real-ESRGAN 前必须走这里，不能把 L* 直接当灰度像素。"""
    return lab_to_rgb(np.stack([L, np.zeros_like(L), np.zeros_like(L)], axis=-1))


def gray_srgb_to_l(gray: np.ndarray) -> np.ndarray:
    """灰度 sRGB -> L*。Real-ESRGAN 输出端用这个回来，全程不经过 Y。"""
    if gray.ndim == 2:
        gray = np.repeat(gray[..., None], 3, axis=-1)
    return rgb_to_l(gray)


def imread_rgb(path) -> np.ndarray:
    import cv2

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def imwrite_rgb(path, rgb: np.ndarray) -> None:
    import cv2

    arr = (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))