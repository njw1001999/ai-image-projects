"""七个阶段。每个阶段只读父阶段的 artifact、只写自己的产物，禁止隐式全局状态。"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .adapters import BaseAdapter, build_adapters
from .colorfix import confidence_map, confidence_to_png, face_color_fix, suppress_blotches
from .config import ROOT
from .cracks import detect_cracks, overlay_candidates
from .db import DB
from .detect import detect_faces, identity_proxy, identity_weight
from .geometry import (Frame, canonical_mask_to_source, feather_mask,
                       source_mask_to_canonical, source_to_canonical_points)
from .guided import guided_upsample_ab
from .hints import apply_hints
from .lab import (gray_srgb_to_l, lab_to_rgb, l_to_gray_srgb, linear_to_srgb,
                  rgb_to_l, rgb_to_lab, srgb_to_linear)
from .storage import ArtifactStore, StoreTileCache


@dataclass
class Ctx:
    db: DB
    store: ArtifactStore
    params: dict
    data_dir: Path
    adapters: dict[str, BaseAdapter]


def make_ctx(db: DB, store: ArtifactStore, params: dict, data_dir: Path) -> Ctx:
    return Ctx(db=db, store=store, params=params, data_dir=data_dir,
               adapters=build_adapters(params, ROOT / "weights"))


# ---------------- io helpers ----------------
def _png_bytes(rgb: np.ndarray) -> bytes:
    import cv2

    arr = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("png encode failed")
    return buf.tobytes()


def _load_rgb(ctx: Ctx, key: str, name: str = "image.png") -> np.ndarray:
    import cv2

    buf = np.frombuffer(ctx.store.read_bytes(key, name), np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def _load_gray(ctx: Ctx, key: str, name: str = "mask.png") -> np.ndarray:
    import cv2

    buf = np.frombuffer(ctx.store.read_bytes(key, name), np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def _hash_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:20]


# ---------------- 1. preprocess ----------------
def _auto_crop(rgb: np.ndarray) -> tuple[int, int, int, int]:
    h, w, _ = rgb.shape
    L = rgb_to_l(rgb)
    rs, rm = L.std(1), L.mean(1) / 100.0
    cs, cm = L.std(0), L.mean(0) / 100.0
    lim_y, lim_x = int(h * 0.15), int(w * 0.15)
    top = left = 0
    while top < lim_y and rs[top] < 4.0 and (rm[top] > 0.85 or rm[top] < 0.15):
        top += 1
    while left < lim_x and cs[left] < 4.0 and (cm[left] > 0.85 or cm[left] < 0.15):
        left += 1
    bot, right = h, w
    while bot > h - lim_y and rs[bot - 1] < 4.0 and (rm[bot - 1] > 0.85 or rm[bot - 1] < 0.15):
        bot -= 1
    while right > w - lim_x and cs[right - 1] < 4.0 and (cm[right - 1] > 0.85 or cm[right - 1] < 0.15):
        right -= 1
    if (right - left) < w * 0.5 or (bot - top) < h * 0.5:
        return 0, 0, w, h
    return left, top, right, bot


def _wb_preserve_l(rgb: np.ndarray, strength: float = 1.0) -> tuple[np.ndarray, dict]:
    """灰世界白平衡：只中和 ab，L* 全程保持原始值。

    经典灰世界在 RGB 通道乘增益；这里取增益后图像的 ab 方向、与原始 ab 按
    `strength` 混合，L 直接复用原始 L*。中和结果只走 LaMa 分支，DDColor 吃
    原始 L，白平衡不会固化进上色输入。
    """
    flat = rgb.reshape(-1, 3)
    mean = flat.mean(0) + 1e-6
    gains = mean.mean() / mean
    lin = srgb_to_linear(rgb) * gains
    wb = linear_to_srgb(lin)
    lab0 = rgb_to_lab(rgb)
    lab_wb = rgb_to_lab(wb)
    ab = lab_wb[..., 1:] * strength + lab0[..., 1:] * (1.0 - strength)
    out = lab_to_rgb(np.stack([lab0[..., 0], ab[..., 0], ab[..., 1]], axis=-1))
    return np.clip(out, 0, 1), {"gains": gains.tolist(), "strength": strength}


def _scratch_mask(rgb: np.ndarray) -> np.ndarray:
    """只保留"细、长、高对比"的结构：普通边缘、五官、砖缝一律不碰。

    上一版用圆核 black-hat 会把眼睛、嘴唇、衣领全部扫进去，
    掩码占比冲到 60%，TELEA 直接把脸抹花 —— 掩码宁可漏检也不能误检。
    """
    import cv2

    gray = np.clip(rgb_to_l(rgb) * 2.55, 0, 255).astype(np.uint8)
    resp = np.zeros_like(gray, dtype=np.float32)
    for angle in (0, 45, 90, 135):
        k = np.zeros((25, 25), np.uint8)
        rad = np.radians(angle)
        dx, dy = int(round(12 * np.cos(rad))), int(round(12 * np.sin(rad)))
        cv2.line(k, (12 - dx, 12 - dy), (12 + dx, 12 + dy), 1, 1)
        dark = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k).astype(np.float32)
        bright = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k).astype(np.float32)
        resp = np.maximum(resp, np.maximum(dark, bright))

    def build(th: float) -> np.ndarray:
        m = (resp > th).astype(np.uint8)
        dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        m = (m.astype(bool) & (dt <= 2.0)).astype(np.uint8)  # 只留细线
        long = np.zeros_like(m)
        for angle in (0, 45, 90, 135):
            k = np.zeros((25, 25), np.uint8)
            rad = np.radians(angle)
            dx, dy = int(round(7 * np.cos(rad))), int(round(7 * np.sin(rad)))
            cv2.line(k, (12 - dx, 12 - dy), (12 + dx, 12 + dy), 1, 1)
            long = np.maximum(long, cv2.morphologyEx(m, cv2.MORPH_OPEN, k))  # 只留够长的
        return cv2.dilate(long, np.ones((3, 3), np.uint8)) * 255

    m = build(28.0)
    if m.mean() / 255.0 > 0.03:
        m = build(36.0)

    # Hough 补抓跨区域长划痕：形态学开运算漏掉的对角长痕，只在响应较强的边缘上找，
    # 长度 >= 18% 长边、宽度 <=2px 才收进掩码；叠加后占比超过 3% 就放弃 Hough 层。
    edges = cv2.Canny(np.clip(resp, 0, 255).astype(np.uint8), 30, 90)
    min_len = int(0.18 * max(gray.shape))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=30,
                            minLineLength=min_len, maxLineGap=16)
    if lines is not None:
        hough = np.zeros_like(gray)
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            cv2.line(hough, (int(x1), int(y1)), (int(x2), int(y2)), 255, 2)
        dt = cv2.distanceTransform((hough > 0).astype(np.uint8), cv2.DIST_L2, 5)
        hough = ((hough > 0) & (dt <= 2.0)).astype(np.uint8) * 255
        combined = np.maximum(m, hough)
        if combined.mean() / 255.0 <= 0.03:
            m = combined

    # 去掉四周 12px 边缘带：老照片白框不是划痕，避免把相框轮廓抹掉。
    border = 12
    m[:border, :] = 0
    m[-border:, :] = 0
    m[:, :border] = 0
    m[:, -border:] = 0
    return m


def _trim_frame(rgb: np.ndarray, max_frac: float = 0.08, k: float = 3.0) -> tuple[int, int, int, int, dict]:
    """可选自动裁边：找四周相框伪影的内边界直线并裁掉（不是把它当损伤去修）。

    相框/装裱/扫描黑边的内边界是一条贯穿整边的直线：沿行（或列）的平均梯度在
    该处出现尖峰，远高于画面内部的纹理基线（≥ k 倍中位数）。只允许在每条边
    外侧 max_frac 的范围内找，且裁后每边至少保留 70%，避免把画面本身裁掉。
    返回 (x0, y0, x1, y1, meta)；没有可靠边界的一侧不裁。
    """
    L = rgb_to_l(rgb) / 100.0
    h, w = L.shape
    if h < 32 or w < 32:
        return 0, 0, w, h, {"sides": {}, "rect": [0, 0, w, h]}

    ey = np.mean(np.abs(L[2:] - L[:-2]), axis=1)
    ey = np.concatenate([[0.0], ey, [0.0]])
    ex = np.mean(np.abs(L[:, 2:] - L[:, :-2]), axis=0)
    ex = np.concatenate([[0.0], ex, [0.0]])
    med_y = max(float(np.median(ey[int(h * 0.15):int(h * 0.85)])), 0.004)
    med_x = max(float(np.median(ex[int(w * 0.15):int(w * 0.85)])), 0.004)
    my, mx = max(4, int(h * max_frac)), max(4, int(w * max_frac))

    x0, y0, x1, y1 = 0, 0, w, h
    sides: dict[str, dict] = {}

    def pick(profile: np.ndarray, n: int, med: float, from_end: bool, band: int) -> int | None:
        """从某条边向内扫描“伪影带”，返回带内边界（裁掉该行之后的内容）。

        起点是边的绝对梯度尖峰，但伪影带内部往往还有一串起伏（例如顶部一排白点，
        能量在 0..18 行持续偏高），所以不取 argmax 单点，而是取**带内最后一个**
        超阈值位置；带内允许 ≤ max(6, 3%·边长) 行的短暂回落。
        """
        thr = k * med
        gap_allow = max(6, int(n * 0.03))
        last = None
        gap = 0
        for d in range(1, band + 1):
            i = (n - 1 - d) if from_end else d
            if profile[i] >= thr and profile[i] >= 0.02:
                last, gap = d, 0
            else:
                gap += 1
                if last is not None and gap > gap_allow:
                    break
        if last is None:
            return None
        i = (n - 1 - last) if from_end else last
        if from_end:
            return i - 1                      # 从底/右裁：峰所在行本身也裁掉
        return i + 2                          # 从顶/左裁：往下/右多让 2px

    c = pick(ey, h, med_y, False, my)
    if c is not None and c < h * 0.3:
        y0 = c
        sides["top"] = {"at": c - 2, "energy": round(float(ey[c - 2]), 3), "ratio": round(float(ey[c - 2] / med_y), 1)}
    c = pick(ey, h, med_y, True, my)
    if c is not None and c > h * 0.7:
        y1 = c
        sides["bottom"] = {"at": c + 1, "energy": round(float(ey[c + 1]), 3), "ratio": round(float(ey[c + 1] / med_y), 1)}
    c = pick(ex, w, med_x, False, mx)
    if c is not None and c < w * 0.3:
        x0 = c
        sides["left"] = {"at": c - 2, "energy": round(float(ex[c - 2]), 3), "ratio": round(float(ex[c - 2] / med_x), 1)}
    c = pick(ex, w, med_x, True, mx)
    if c is not None and c > w * 0.7:
        x1 = c
        sides["right"] = {"at": c + 1, "energy": round(float(ex[c + 1]), 3), "ratio": round(float(ex[c + 1] / med_x), 1)}

    if (x1 - x0) < 0.7 * w or (y1 - y0) < 0.7 * h:
        return 0, 0, w, h, {"sides": {}, "rect": [0, 0, w, h], "rejected": "kept<70%"}
    return x0, y0, x1, y1, {"sides": sides, "rect": [int(x0), int(y0), int(x1), int(y1)]}


def _canonical_rect(src: np.ndarray, params: dict) -> tuple[tuple[int, int, int, int], dict | None]:
    """canonical frame 的唯一入口：返回源图坐标系下的裁剪矩形 (x0,y0,x1,y1) 与裁边 meta。

    顺序固定在预处理最前端：`_auto_crop` 去均匀边框 → 可选 `_trim_frame` 切相框伪影带。
    下游（白平衡、划痕掩码、裂纹检测、超分 tile、上色、合成、人脸、后处理）全部只认
    这个矩形切出的 canonical 图。用户输入（掩码 / hint）一律存源图坐标，消费时按
    当前 crop_rect 用 geometry 的同一组映射函数换算，不再写 per-consumer 的 delta 平移。
    """
    h, w = src.shape[:2]
    if params.get("crop", True):
        x0, y0, x1, y1 = _auto_crop(src)
    else:
        x0, y0, x1, y1 = 0, 0, w, h
    trim_meta = None
    if params.get("trim_border", False):
        tx0, ty0, tx1, ty1, trim_meta = _trim_frame(src[y0:y1, x0:x1])
        x0, y0, x1, y1 = x0 + tx0, y0 + ty0, x0 + tx1, y0 + ty1
    return (int(x0), int(y0), int(x1), int(y1)), trim_meta


def stage_preprocess(ctx: Ctx, task: dict, run: dict, deps: dict[str, str]) -> tuple[str, dict]:
    key = run["input_key"]
    src = _load_rgb(ctx, deps["source"], "source.png")
    params = ctx.params["preprocess"]
    (x0, y0, x1, y1), trim_meta = _canonical_rect(src, params)
    canon = src[y0:y1, x0:x1]
    strength = float(params.get("wb_strength", 1.0))
    wb, wb_meta = _wb_preserve_l(canon, strength)
    mask = _scratch_mask(wb)

    # 几何判据的裂纹候选（Hough 直线 + 亮脊两侧对称 + 低饱和）：与 _scratch_mask 互补。
    # 实测负样本误检率 0.000%（< 0.5% 阈值，见 scripts/diag_crack.py），但默认仍只做提示层：
    # crack_auto=True 才自动并入 inpaint 掩码；否则等用户在前端「疑似裂纹」图层里确认。
    crack_meta: dict = {"n": 0, "candidates": [], "auto": False}
    extra_files: dict[str, bytes] = {}
    if params.get("crack_hough", True):
        cr = detect_cracks(wb)
        auto = bool(params.get("crack_auto", False))
        crack_meta = {"n": cr["n"], "candidates": cr["candidates"], "auto": auto}
        extra_files["cracks.png"] = _png_bytes(np.repeat(cr["mask"][..., None] / 255.0, 3, -1))
        extra_files["cracks_overlay.png"] = _png_bytes(overlay_candidates(canon, cr["candidates"]))
        if auto and cr["n"] > 0:
            mask = np.maximum(mask, cr["mask"])
    meta = {
        "crop_rect": [x0, y0, x1, y1],
        "orig_size": [int(src.shape[1]), int(src.shape[0])],
        "size": [int(canon.shape[1]), int(canon.shape[0])],
        "frame": Frame(w=canon.shape[1], h=canon.shape[0]).to_json(),
        "wb": wb_meta,
        "mask_ratio": float((mask > 127).mean()),
        "trim": trim_meta,
        "cracks": crack_meta,
    }
    # 两个分支分开存：image.png 是原始 canonical（DDColor 取它的 L），
    # wb.png 是只中和过 ab 的版本（LaMa 专用），避免白平衡污染上色输入。
    ctx.store.put(key, files={"image.png": _png_bytes(canon), "wb.png": _png_bytes(wb),
                              "mask.png": _png_bytes(np.repeat(mask[..., None] / 255.0, 3, -1)),
                              **extra_files},
                  meta=meta)
    return key, meta


# ---------------- 2. inpaint ----------------
def stage_inpaint(ctx: Ctx, task: dict, run: dict, deps: dict[str, str]) -> tuple[str, dict]:
    import cv2

    key = run["input_key"]
    # 消融分支允许把修复接到别的产物上（sr_first：修超分结果；lama_last：修上色结果）
    rgb = _load_rgb(ctx, deps["src"]) if "src" in deps else _load_rgb(ctx, deps["preprocess"], "wb.png")
    mask = _load_gray(ctx, deps["preprocess"]).copy()
    user_key = (task.get("params") or {}).get("user_mask")
    if user_key and ctx.store.exists(user_key):
        user = _load_gray(ctx, user_key)
        um, pm = ctx.store.meta(user_key), ctx.store.meta(deps["preprocess"])
        rect = pm.get("crop_rect")
        aligned = None
        if um.get("frame") == "source" and rect:
            # 用户掩码存源图坐标：按当前 canonical 的 crop_rect 一次性裁出对齐的掩码
            aligned = source_mask_to_canonical(user, rect)
        elif um.get("crop_rect") and rect and pm.get("orig_size"):
            # 兼容旧 artifact：掩码当时存的是旧 canonical 坐标，先按旧 crop_rect 放回
            # 源图坐标再裁到新 canonical（旧版这里是对两份 crop_rect 手写 delta 平移）
            src_mask = canonical_mask_to_source(user, um["crop_rect"], pm["orig_size"])
            aligned = source_mask_to_canonical(src_mask, rect)
        elif user.shape == mask.shape:
            aligned = user
        if aligned is not None:
            if aligned.shape[:2] != mask.shape[:2]:
                aligned = cv2.resize(aligned, (mask.shape[1], mask.shape[0]),
                                     interpolation=cv2.INTER_NEAREST)
            mask = np.maximum(mask, aligned)
    # 消融分支接到超分/上色产物上时，帧尺寸是 canonical 的 scale 倍，掩码按最近邻对齐。
    if mask.shape[:2] != rgb.shape[:2]:
        mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    d = int(ctx.params["inpaint"].get("dilate", 2))
    if d > 0:
        mask = cv2.dilate(mask, np.ones((2 * d + 1, 2 * d + 1), np.uint8))
    adapter = ctx.adapters["inpaint"]
    # 注：曾试过“以旧 inpaint 结果为底、只对新增掩码做 LaMa（增量修复）”来让下游 SR 命中
    # tile 缓存，实测质量不可接受：自动划痕掩码与裂纹亮脊交叉处是空洞，软融合在空洞边缘
    # 退回底图，裂纹走廊内亮脊残留比例 0.063（完整重跑为 0.009）。质量优先，保留整图重跑。
    out = adapter.run(rgb, mask)
    meta = {"mask_ratio": float((mask > 127).mean()), "adapter": adapter.info.__dict__,
            "fallback": bool(getattr(adapter, "last_fallback", False))}
    ctx.store.put(key, files={"image.png": _png_bytes(out)}, meta=meta)
    return key, meta


# ---------------- 3. sr ----------------
def stage_sr(ctx: Ctx, task: dict, run: dict, deps: dict[str, str]) -> tuple[str, dict]:
    key = run["input_key"]
    src_name = "src" if "src" in deps else "inpaint"
    rgb = _load_rgb(ctx, deps[src_name])
    L = rgb_to_l(rgb)
    gray = l_to_gray_srgb(L)                     # L* -> 中性灰 sRGB，唯一一次色彩空间切换
    scale = int(ctx.params["sr"].get("scale", 2))
    # 空间局部性：SR 分块推断，每块输出按「块输入像素哈希」缓存。
    # 换 hint 时 inpaint 产物完全没变（sr key 不变→整段命中）；换画笔掩码时 inpaint 只改
    # 掩码内像素，没被碰到的 tile 输入逐字节相同 → 命中缓存，只重算受影响的 tile。
    tile_cache = StoreTileCache(ctx.store)
    up = ctx.adapters["sr"].run(gray, scale, cache=tile_cache)
    L_h = gray_srgb_to_l(up)                     # 输出端 rgb2lab 取 L*，全程不经过 Y
    h, w = L_h.shape
    faces = detect_faces(L_h, min_size=max(24, int(0.03 * max(h, w))),
                         max_faces=int(ctx.params["face"].get("max_faces", 4)))
    frame = Frame(w=w, h=h, scale=float(scale))
    frac = np.array([[b[0] / w, b[1] / h, b[2] / w, b[3] / h] for b in faces], np.float32).reshape(-1, 4)
    meta = {"frame": frame.to_json(), "faces_norm": frac.tolist(),
            "size": [int(w), int(h)], "adapter": ctx.adapters["sr"].info.__dict__,
            "tiles": {"hits": tile_cache.hits, "misses": tile_cache.misses,
                      "total": tile_cache.hits + tile_cache.misses,
                      "tile_size": int(ctx.params["sr"].get("tile", 512))}}
    # 中性灰 RGB 预览一并落盘：消融分支（sr_first / lama_last）的修复阶段要读 RGB。
    ctx.store.put(key, arrays={"L_h": L_h.astype(np.float16)},
                  files={"image.png": _png_bytes(up)}, meta=meta)
    return key, meta


# ---------------- 4. colorize ----------------
def stage_colorize(ctx: Ctx, task: dict, run: dict, deps: dict[str, str]) -> tuple[str, dict]:
    import cv2

    key = run["input_key"]
    rgb = _load_rgb(ctx, deps["preprocess"])  # 原始 canonical 的 L，不吃中和/修复结果
    L = rgb_to_l(rgb)
    h0, w0 = L.shape
    size = int(ctx.params["colorize"].get("size", 256))
    s = size / max(h0, w0)
    w1, h1 = max(32, int(round(w0 * s))), max(32, int(round(h0 * s)))
    L_low = cv2.resize(L, (w1, h1), interpolation=cv2.INTER_AREA)
    ab = ctx.adapters["colorize"].run(L_low)

    hints = (task.get("params") or {}).get("hints") or []
    if hints:
        # hint 统一存源图坐标；按当前 canonical 的 crop_rect 换算回 canonical 再缩放到 ab 网格。
        # 开/关裁边后 canonical 变了，同一批源图 hint 仍落在同一语义位置。
        pre_meta = ctx.store.meta(deps["preprocess"])
        (hx0, hy0, hx1, hy1) = pre_meta.get("crop_rect") or pre_meta.get("size") or [0, 0, w0, h0]
        pts_c = source_to_canonical_points([[p["x"], p["y"]] for p in hints], (hx0, hy0, hx1, hy1))
        pts = [{"x": float(xy[0]) * w1 / w0, "y": float(xy[1]) * h1 / h0, "color": p["color"]}
               for p, xy in zip(hints, pts_c)]
        # pre_meta 的 crop_rect 是源图坐标；w0,h0 是 canonical 尺寸（= rect 宽高）
        ab = apply_hints(ab, L_low, pts)
    meta = {"grid": [int(w1), int(h1)], "hints": len(hints),
            "adapter": ctx.adapters["colorize"].info.__dict__}
    ctx.store.put(key, arrays={"ab": ab.astype(np.float32), "l_low": L_low.astype(np.float16)}, meta=meta)
    return key, meta


# ---------------- 5. composite ----------------
def stage_composite(ctx: Ctx, task: dict, run: dict, deps: dict[str, str]) -> tuple[str, dict]:
    import cv2

    key = run["input_key"]
    L_h = ctx.store.get(deps["sr"], "L_h").astype(np.float32)
    ab_low = ctx.store.get(deps["colorize"], "ab").astype(np.float32)
    L_low = ctx.store.get(deps["colorize"], "l_low").astype(np.float32)
    p = ctx.params.get("composite", {})

    # 置信度与抑制都在低分辨率 ab 网格上做：幻觉就发生在这里，等到高分辨率再算会被
    # 系数上采样提前扩散。hint 落点周围强制拉满置信度，避免用户意图被"自动修复"抹掉。
    conf, parts, aux = confidence_map(
        L_low, ab_low,
        edge_ref=float(p.get("conf_edge", 4.0)),
        tau=float(p.get("conf_tau", 10.0)),
        sat_ref=float(p.get("conf_sat", 22.0)),
        med_k=int(p.get("conf_med", 15)),
        flat_gain=float(p.get("conf_flat_gain", 1.0)),
        pal_w=float(p.get("conf_hue_opp", 1.05)),
        seam_w=float(p.get("conf_seam", 0.45)),
        white_w=float(p.get("conf_white", 0.40)),
        seam_sigma=float(p.get("conf_seam_sigma", 14.0)),
        skin_protect=float(p.get("conf_skin_protect", 0.85)),
        hue_multi=bool(p.get("blotch_hue_multi", True)),
        peak_k=int(p.get("hue_peaks", 2)),
        bc_thresh=float(p.get("hue_bc_thresh", 0.55)),
        dead_min=float(p.get("hue_dead_min", 5.0)),
        return_aux=True,
    )
    hints = (task.get("params") or {}).get("hints") or []
    if hints:
        # hint 存源图坐标：先按当前 canonical 的 crop_rect 换回 canonical，再按 Frame 的
        # canonical 尺寸（L_h / scale）归一到 ab 网格比例。旧实现直接除 frame.w（L_h 宽），
        # 倍率 = scale 时落点会偏到半程，这里一并修正。
        frame = Frame.from_json(ctx.store.meta(deps["sr"]).get("frame") or {"w": L_h.shape[1], "h": L_h.shape[0], "scale": 1.0})
        pre_meta = ctx.store.meta(deps["preprocess"])
        rect = pre_meta.get("crop_rect") or [0, 0, int(round(frame.w / max(frame.scale, 1e-6))),
                                             int(round(frame.h / max(frame.scale, 1e-6)))]
        pts_c = source_to_canonical_points([[hp["x"], hp["y"]] for hp in hints], rect)
        canon_w = frame.w / max(frame.scale, 1e-6)
        canon_h = frame.h / max(frame.scale, 1e-6)
        h1, w1 = L_low.shape
        radius = float(p.get("hint_protect", 0.08)) * max(h1, w1)
        yy, xx = np.mgrid[0:h1, 0:w1]
        for hp, xy in zip(hints, pts_c):
            px = float(xy[0]) / max(canon_w, 1.0) * w1
            py = float(xy[1]) / max(canon_h, 1.0) * h1
            d2 = (xx - px) ** 2 + (yy - py) ** 2
            conf = np.maximum(conf, np.exp(-d2 / max(radius, 1.0) ** 2))

    strength = float(p.get("blotch_strength", 0.85)) if p.get("blotch_fix", True) else 0.0
    hue_lock = float(p.get("blotch_hue_lock", 0.8))
    if parts.get("multi_peak"):
        # 强双峰（雪景红衣、彩色招牌）说明"全图一个主色调"这个前提不成立：
        # 此时色相锁定会把一整块正经颜色往另一簇上拧，所以直接关掉，
        # 强度也压到 40%，只留"孤立大饱和块去色"这一条兜底。
        strength *= 0.4
        hue_lock = 0.0
    ab_low_fix = suppress_blotches(ab_low, conf, strength=strength,
                                   sigma_ratio=float(p.get("blotch_sigma", 0.10)),
                                   neutral_w=float(p.get("blotch_neutral", 0.35)),
                                   hue_opp=aux["hue_opp"],
                                   neutral_hue=float(p.get("blotch_neutral_hue", 0.55)),
                                   hue_anchor=aux["anchor"],
                                   hue_lock=hue_lock,
                                   neutral_skip=float(p.get("hue_neutral_skip", 0.0)))

    ab_h = guided_upsample_ab(L_h, ab_low_fix, radius=16, eps=1e-4)
    rgb = lab_to_rgb(np.concatenate([L_h[..., None], ab_h], -1))

    H, W = L_h.shape
    conf_h = cv2.resize(conf, (W, H), interpolation=cv2.INTER_LINEAR)
    meta = {"size": [int(W), int(H)],
            "confidence": {**parts, "blotch_strength": round(strength, 3),
                           "hue_lock": round(hue_lock, 3),
                           "low_ratio_after": float((conf < 0.35).mean())}}
    ctx.store.put(key, arrays={"ab_h": ab_h.astype(np.float16), "conf": conf_h.astype(np.float16)},
                  files={"preview.png": _png_bytes(rgb),
                         "confidence.png": confidence_to_png(conf_h, float(p.get("conf_ui_frac", 0.08)))},
                  meta=meta)
    return key, meta


# ---------------- 6. face ----------------
def stage_face(ctx: Ctx, task: dict, run: dict, deps: dict[str, str]) -> tuple[str, dict]:
    import cv2

    key = run["input_key"]
    if not ctx.params["face"].get("enabled", True):
        rgb = _load_rgb(ctx, deps["composite"], "preview.png")
        meta = {"skipped": "face disabled"}
        ctx.store.put(key, files={"image.png": _png_bytes(rgb)}, meta=meta)
        return key, meta

    sr_meta = ctx.store.meta(deps["sr"])
    L_h = ctx.store.get(deps["sr"], "L_h").astype(np.float32)
    ab_h = ctx.store.get(deps["composite"], "ab_h").astype(np.float32)
    rgb = _load_rgb(ctx, deps["composite"], "preview.png")
    h, w = L_h.shape
    faces = []
    for nx0, ny0, nx1, ny1 in sr_meta.get("faces_norm", []):
        box = (nx0 * w, ny0 * h, nx1 * w, ny1 * h)
        x0, y0 = max(0, int(box[0] - 0.1 * (box[2] - box[0]))), max(0, int(box[1] - 0.1 * (box[3] - box[1])))
        x1, y1 = min(w, int(box[2] + 0.1 * (box[2] - box[0]))), min(h, int(box[3] + 0.1 * (box[3] - box[1])))
        if x1 - x0 < 16 or y1 - y0 < 16:
            continue
        faces.append((x0, y0, x1, y1))

    stats = []
    for (x0, y0, x1, y1) in faces:
        crop_L = L_h[y0:y1, x0:x1]
        crop_rgb = rgb[y0:y1, x0:x1]
        cache_key = f"facegfpgan:1:{_hash_array(crop_L)}:{ctx.adapters['face'].fingerprint()}"
        if ctx.store.exists(cache_key):
            residual = ctx.store.get(cache_key, "residual").astype(np.float32)
            L_enh = ctx.store.get(cache_key, "L_enh").astype(np.float32)
            hit = True
        else:
            enh = ctx.adapters["face"].run(crop_rgb)
            L_enh = rgb_to_l(enh)
            res = L_enh - crop_L
            sigma = max(1.0, 0.02 * min(crop_L.shape))
            res = res - cv2.GaussianBlur(res, (0, 0), sigma)   # 只要高频结构，挡掉整体色调漂移
            residual = res.astype(np.float32)
            ctx.store.put(cache_key, arrays={"residual": residual.astype(np.float16),
                                             "L_enh": L_enh.astype(np.float16)},
                          meta={"adapter": ctx.adapters["face"].info.__dict__})
            hit = False

        sim = identity_proxy(crop_rgb, np.repeat(L_enh[..., None] / 100.0, 3, -1))
        w_id = identity_weight(sim, float(ctx.params["face"].get("id_low", 0.35)),
                               float(ctx.params["face"].get("id_high", 0.65)))
        fm = feather_mask(crop_L.shape, (0, 0, crop_L.shape[1], crop_L.shape[0]), dilate=0, blur=9)
        L_fixed = np.clip(crop_L + w_id * fm * residual, 0, 100)

        # 结构（GFPGAN 残差）与颜色分开处理：残差只管高频，亮度和肤色走
        # face_color_fix，避免 GFPGAN 自带的肤色先验把脸压暗、发丝染成铜黄。
        fp = ctx.params["face"]
        # 羽化权重必须**在裁切边界严格为 0**：贴边矩形做高斯模糊后边界值约 0.5，
        # 相当于只推了一半修正量，会在脖子/发际线留一条直线色阶。用距离斜坡代替。
        ch, cw = crop_L.shape
        bf = max(2.0, float(fp.get("feather", 0.06)) * min(ch, cw))
        fy = np.minimum(np.arange(ch), np.arange(ch)[::-1]).astype(np.float32)
        fx = np.minimum(np.arange(cw), np.arange(cw)[::-1]).astype(np.float32)
        blend = np.clip(np.minimum(fy[:, None], fx[None, :]) / bf, 0.0, 1.0) ** 0.7
        if fp.get("color_fix", True):
            crop_ab = ab_h[y0:y1, x0:x1]
            L_fixed, ab_fixed, fstats = face_color_fix(
                crop_rgb, L_fixed, crop_ab,
                lift=float(fp.get("lift", 0.55)),
                target_L=float(fp.get("target_L", 63.0)),
                skin_strength=float(fp.get("skin_strength", 0.75)),
                hair_strength=float(fp.get("hair_strength", 0.55)),
            )
            # 羽化后写回：硬贴脸框会在脖子/发际线留下一条直线接缝（框边即色阶）
            ab_h[y0:y1, x0:x1] = crop_ab * (1 - blend[..., None]) + ab_fixed * blend[..., None]
        else:
            fstats = {}
        L_h[y0:y1, x0:x1] = crop_L * (1 - blend) + L_fixed * blend
        stats.append({"box": [x0, y0, x1, y1], "sim": round(sim, 3), "w": round(w_id, 3),
                      "cache": hit, "color": fstats})

    out = lab_to_rgb(np.concatenate([L_h[..., None], ab_h], -1))
    meta = {"faces": stats, "adapter": ctx.adapters["face"].info.__dict__,
            "size": [int(w), int(h)]}
    # 置信度图随人脸结果一起带下去：post 收尾时还要按它压一次色度，
    # 而 post 的依赖只有 face（不直接依赖 composite）。
    conf = ctx.store.get(deps["composite"], "conf").astype(np.float32)
    ctx.store.put(key, arrays={"conf": conf.astype(np.float16)},
                  files={"image.png": _png_bytes(out)}, meta=meta)
    return key, meta


# ---------------- 7. post ----------------
def stage_post(ctx: Ctx, task: dict, run: dict, deps: dict[str, str]) -> tuple[str, dict]:
    import cv2

    key = run["input_key"]
    rgb = _load_rgb(ctx, deps["face"])
    if not ctx.params["post"].get("enabled", True):
        meta = {"skipped": "post disabled"}
        ctx.store.put(key, files={"image.png": _png_bytes(rgb)}, meta=meta)
        return key, meta

    lab = rgb_to_lab(rgb)
    p = ctx.params["post"]

    ycc = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2YCrCb).astype(np.float32)
    skin = ((ycc[..., 1] > 133) & (ycc[..., 1] < 173) & (ycc[..., 2] > 77) & (ycc[..., 2] < 127)).astype(np.float32)
    skin = cv2.GaussianBlur(skin, (0, 0), 3)
    s = float(p.get("skin", 0.35)) * skin
    lab[..., 1] = lab[..., 1] * (1 - s) + 12.5 * s
    lab[..., 2] = lab[..., 2] * (1 - s) + 18.0 * s

    # 低梯度区色相一致性：大片无纹理区域（毛领、墙面、天空）DDColor 的色相会在
    # 相邻块之间跳变（同一件白毛领左边偏黄右边偏绿）。平坦处改用大半径平滑后的
    # ab，纹理/五官处保留原色；权重由 L* 梯度决定，不会糊掉结构。
    unify = float(p.get("flat_unify", 0.0))
    if unify > 0:
        L = lab[..., 0]
        gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy) / 8.0
        thresh = float(p.get("flat_thresh", 0.6))
        flat_w = np.exp(-(grad / max(thresh, 1e-3)) ** 2)
        sigma = float(p.get("unify_sigma", 0.06)) * max(lab.shape[:2])
        ab_low = cv2.GaussianBlur(lab[..., 1:], (0, 0), sigma)
        k = (unify * flat_w)[..., None]
        ab = lab[..., 1:] * (1 - k) + ab_low * k

        # 白点锚定：大块近白、无纹理的区域（毛领、衬衫、墙面）灰度里没有任何颜色证据，
        # DDColor 在那里会给出跳变色相（同一件白毛领一半偏黄一半偏绿）。把这类像素的
        # ab 拉向"奶油白"，按亮度与平坦度双门限软混合。
        lo, hi = float(p.get("white_lo", 78.0)), float(p.get("white_hi", 92.0))
        wa = (np.clip((L - lo) / max(hi - lo, 1e-3), 0.0, 1.0) * flat_w)[..., None]
        anchor = np.array(p.get("white_anchor", [0.0, 6.0]), np.float32)
        lab[..., 1:] = ab * (1 - wa) + anchor * wa
    else:
        flat_w = None

    # 高光/阴影两端灰度里没有颜色证据，DDColor 在那里给什么色都不该信：
    # L* > 92 或 < 8 时把色度软衰减到 0，避免过曝区被涂成青绿。
    if p.get("hl_taper", True):
        Lc = lab[..., 0][..., None]
        w_hi = np.clip((100.0 - Lc) / 8.0, 0.0, 1.0)
        w_lo = np.clip(Lc / 8.0, 0.0, 1.0)
        lab[..., 1:] = lab[..., 1:] * np.minimum(w_hi, w_lo)

    clip_v = float(p.get("chroma_clip", 60.0))
    for c in (1, 2):
        ch = lab[..., c]
        lab[..., c] = np.where(np.abs(ch) > clip_v, np.sign(ch) * clip_v, ch)

    # 置信度收尾：composite 那里已经用邻域色把低置信区换过一次，但"邻域也是斑"
    # 时仍会留残余色偏（这次复检里右侧背景就还剩一层青）。这里按置信度把色度
    # 再乘一次衰减——低置信 = 缩小色度，等于往中性灰靠，但保留少量取向，
    # 不会把整块洗成死灰。肤色（YCrCb 掩码）豁免，避免把脸洗成蜡。
    taper = float(p.get("conf_taper", 0.0))
    if taper > 0:
        try:
            conf = ctx.store.get(deps["face"], "conf").astype(np.float32)
            if conf.shape != lab.shape[:2]:
                conf = cv2.resize(conf, (lab.shape[1], lab.shape[0]), interpolation=cv2.INTER_LINEAR)
            keep = 1.0 - taper * (1.0 - np.clip(conf, 0.0, 1.0))
            keep = keep * (1.0 - np.clip(skin, 0.0, 1.0)) + np.clip(skin, 0.0, 1.0)
            lab[..., 1:] = lab[..., 1:] * keep[..., None]
        except (FileNotFoundError, KeyError):
            taper = 0.0   # 老 artifact 没有 conf：跳过，不因此让整条链失败

    ab = lab[..., 1:]
    center = ab.reshape(-1, 2).mean(0)
    if np.abs(center).max() > 3.0:
        lab[..., 1:] = ab - center * float(p.get("balance", 0.1))

    out = lab_to_rgb(lab)
    meta = {"size": [int(out.shape[1]), int(out.shape[0])],
            "skin_ratio": float(skin.mean()), "mean_ab": center.round(3).tolist(),
            "flat_unify": unify,
            "colorfulness": float(np.abs(lab[..., 1:]).mean())}
    ctx.store.put(key, files={"image.png": _png_bytes(out)}, meta=meta)
    return key, meta


STAGES = {
    "preprocess": stage_preprocess,
    "inpaint": stage_inpaint,
    "sr": stage_sr,
    "colorize": stage_colorize,
    "composite": stage_composite,
    "face": stage_face,
    "post": stage_post,
}

DAG = {
    "preprocess": [],
    "inpaint": ["preprocess"],
    "sr": ["inpaint"],
    "colorize": ["preprocess"],
    "composite": ["sr", "colorize", "preprocess"],   # preprocess 提供 crop_rect：把源图坐标的 hint 换回 canonical
    "face": ["composite", "sr"],
    "post": ["face"],
}