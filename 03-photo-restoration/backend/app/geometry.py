"""显式坐标系映射：源图（原图）坐标 ↔ canonical 坐标 ↔ 各阶段帧。

- **源图坐标系**：上传并做 EXIF 校正后的原图（preprocess meta 的 `orig_size`）。
  用户持久输入（画笔掩码、点选 hint）一律存这个坐标系，和它是在哪一代 canonical 上
  画的无关。
- **canonical 坐标系**：预处理唯一入口 `_canonical_rect`（auto_crop + 可选裁边）在源图上
  裁出的矩形 `crop_rect = [x0,y0,x1,y1]` 内的像素坐标；所有阶段（白平衡/掩码/裂纹/
  超分 tile/上色/合成/人脸/后处理）只在这个坐标系里工作。
- 消费端（inpaint / colorize / composite）一律用下面这组函数把源图坐标换到当前
  canonical，不写任何 per-consumer 的 delta 平移补丁。

canonical 之上（ab 网格 / L_h / 前端显示）仍只用 Frame 的 (scale, ox, oy) 描述，
禁止在业务代码里临时乘除缩放比。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def rect_xy(rect) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = (int(round(float(v))) for v in rect)
    return x0, y0, x1, y1


def canonical_to_source_points(pts, rect) -> np.ndarray:
    """canonical 坐标 → 源图坐标（纯平移：canonical 是源图的裁切，不缩放）。"""
    p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    x0, y0, _, _ = rect_xy(rect)
    return p + np.array([x0, y0], dtype=np.float32)


def source_to_canonical_points(pts, rect) -> np.ndarray:
    """源图坐标 → 当前 canonical 坐标。"""
    p = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    x0, y0, _, _ = rect_xy(rect)
    return p - np.array([x0, y0], dtype=np.float32)


def canonical_mask_to_source(mask: np.ndarray, rect, orig_size) -> np.ndarray:
    """把 canonical 尺寸的掩码放回源图画幅（canonical 原点落在 rect 的左上角）。"""
    x0, y0, _, _ = rect_xy(rect)
    ow, oh = int(orig_size[0]), int(orig_size[1])
    mh, mw = mask.shape[:2]
    out = np.zeros((oh, ow), dtype=mask.dtype)
    dx0, dy0 = max(x0, 0), max(y0, 0)
    dx1, dy1 = min(x0 + mw, ow), min(y0 + mh, oh)
    if dx1 > dx0 and dy1 > dy0:
        out[dy0:dy1, dx0:dx1] = mask[dy0 - y0:dy1 - y0, dx0 - x0:dx1 - x0]
    return out


def source_mask_to_canonical(mask_src: np.ndarray, rect) -> np.ndarray:
    """从源图掩码裁出当前 canonical 区域（越界部分补 0）。"""
    x0, y0, x1, y1 = rect_xy(rect)
    sh, sw = mask_src.shape[:2]
    out = np.zeros((max(y1 - y0, 0), max(x1 - x0, 0)), dtype=mask_src.dtype)
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x1, sw), min(y1, sh)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = mask_src[sy0:sy1, sx0:sx1]
    return out


@dataclass(frozen=True)
class Frame:
    w: int
    h: int
    scale: float = 1.0
    ox: float = 0.0
    oy: float = 0.0

    def map_points(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        return pts * self.scale + np.array([self.ox, self.oy], dtype=np.float32)

    def unmap_points(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
        return (pts - np.array([self.ox, self.oy], dtype=np.float32)) / self.scale

    def map_box(self, box) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = box
        p0 = self.map_points([[x0, y0]])[0]
        p1 = self.map_points([[x1, y1]])[0]
        return float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])

    def to_json(self) -> dict:
        return {"w": self.w, "h": self.h, "scale": self.scale, "ox": self.ox, "oy": self.oy}

    @classmethod
    def from_json(cls, d: dict) -> "Frame":
        return cls(w=int(d["w"]), h=int(d["h"]), scale=float(d["scale"]),
                   ox=float(d.get("ox", 0.0)), oy=float(d.get("oy", 0.0)))


def crop_pad(arr: np.ndarray, pad: int, expected_hw: tuple[int, int]) -> np.ndarray:
    """把分块推理结果里的 padding 精确裁掉再校验尺寸。

    padding 回退差一个像素，掩码和图像就错半像素，hint 在缩放后会整体飘。
    """
    h, w = expected_hw
    out = arr[pad:pad + h, pad:pad + w]
    if out.shape[:2] != (h, w):
        raise ValueError(f"tile padding mismatch: got {out.shape[:2]}, expected {(h, w)}")
    return out


def expand_box(box, ratio: float, w: int, h: int):
    x0, y0, x1, y1 = box
    cw, ch = x1 - x0, y1 - y0
    dx, dy = cw * ratio, ch * ratio
    return (max(0.0, x0 - dx), max(0.0, y0 - dy), min(float(w), x1 + dx), min(float(h), y1 + dy))


def feather_mask(shape: tuple[int, int], box, dilate: int = 6, blur: int = 9) -> np.ndarray:
    """人脸区域羽化权重：膨胀后高斯羽化，避免贴回出现硬边。"""
    import cv2

    h, w = shape
    m = np.zeros((h, w), np.float32)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    cv2.rectangle(m, (x0, y0), (x1, y1), 1.0, -1)
    if dilate > 0:
        m = cv2.dilate(m, np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8))
    if blur > 0:
        k = blur if blur % 2 == 1 else blur + 1
        m = cv2.GaussianBlur(m, (k, k), 0)
    return np.clip(m, 0.0, 1.0)