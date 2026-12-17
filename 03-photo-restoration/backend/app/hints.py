"""点选颜色提示（hint）：在亮度+边缘空间做测地距离传播。

不用随机游走解稀疏线性系统，是因为在 ab 的低分辨率网格上（<=256²），
8 邻域 Dijkstra 的代价可控（单点约 0.1~0.3s），而且完全确定性、易复现；
权重图直接和 DDColor 的 ab₀ 做凸组合，不改变模型，也不需要训练。
"""
from __future__ import annotations

import heapq

import numpy as np

from .lab import rgb_to_lab

HINT_VERSION = "geo-v2"  # 改传播参数必须升版本，否则内容寻址会命中旧产物


def hex_to_rgb(color: str) -> tuple[float, float, float]:
    c = color.strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    return tuple(int(c[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def color_to_ab(color: str) -> np.ndarray:
    r, g, b = hex_to_rgb(color)
    lab = rgb_to_lab(np.array([[[r, g, b]]], np.float32))[0, 0]
    return lab[1:].astype(np.float32)


def geodesic_distance(L: np.ndarray, seeds: list[tuple[int, int]], edge_k: float = 4.0) -> np.ndarray:
    """L: (h,w) 0..100；返回每个像素到最近种子的测地距离（单位：像素）。"""
    h, w = L.shape
    dist = np.full((h, w), np.inf, np.float32)
    Lf = L.astype(np.float32)
    pq: list[tuple[float, int, int]] = []
    for x, y in seeds:
        if 0 <= x < w and 0 <= y < h:
            dist[y, x] = 0.0
            heapq.heappush(pq, (0.0, x, y))
    dirs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]
    while pq:
        d, x, y = heapq.heappop(pq)
        if d > dist[y, x] + 1e-6:
            continue
        base = Lf[y, x]
        for dx, dy, step in dirs:
            nx, ny = x + dx, y + dy
            if nx < 0 or ny < 0 or nx >= w or ny >= h:
                continue
            nd = d + step * (1.0 + edge_k * abs(float(Lf[ny, nx]) - float(base)) / 10.0)
            if nd < dist[ny, nx] - 1e-6:
                dist[ny, nx] = nd
                heapq.heappush(pq, (nd, nx, ny))
    return dist


def hint_weights(
    L_grid: np.ndarray,
    seeds: list[tuple[int, int]],
    tau_px: float,
    edge_k: float = 4.0,
) -> np.ndarray:
    """返回 (n,h,w) 的权重图，单点最大 1，指数衰减。"""
    out = []
    for s in seeds:
        d = geodesic_distance(L_grid, [s], edge_k=edge_k)
        out.append(np.exp(-np.clip(d, 0, None) / max(tau_px, 1e-3)))
    return np.stack(out, 0).astype(np.float32) if out else np.zeros((0,) + L_grid.shape, np.float32)


def apply_hints(
    ab0: np.ndarray,
    L_grid: np.ndarray,
    points: list[dict],
    tau_ratio: float = 0.12,
    max_total: float = 0.9,
) -> np.ndarray:
    """points: [{"x","y","color"}]，坐标已在 ab 网格上。
    ab = Σ wᵢ·abᵢ + (1 − Σw)·ab₀，Σw 截断到 max_total，避免完全覆盖模型结果。
    """
    if not points:
        return ab0
    h, w = L_grid.shape
    seeds = [(int(round(p["x"])), int(round(p["y"]))) for p in points]
    tau = tau_ratio * float(np.hypot(h, w))
    weights = hint_weights(L_grid, seeds, tau)
    weights = np.clip(weights, 0.0, 1.0)
    total = weights.sum(0)
    scale = np.minimum(1.0, max_total / np.maximum(total, 1e-6))
    weights = weights * scale[None]
    residual = (1.0 - weights.sum(0)).clip(0.0, 1.0)[..., None]
    acc = np.zeros_like(ab0, dtype=np.float32)
    for i, p in enumerate(points):
        acc += weights[i][..., None] * color_to_ab(p["color"])[None, None, :]
    out = acc + residual * ab0
    return np.clip(out, -110.0, 110.0).astype(np.float32)