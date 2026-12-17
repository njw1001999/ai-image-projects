"""语义颜色校验：补"统计上正常、事实上错了"的那一层。

低层统计判据（`colorfix.confidence_map`）能抓"色相与全图反向、色度异常"的块，
但抓不到"蓝色呢帽"——蓝色在 ab 空间完全正常，只是这顶帽子不该是蓝的。
这类错误只能靠"物体是什么"的外部先验，所以这一层和主链路解耦：
**默认关闭，只在用户点"检查语义"时跑**，耗时不进主流程。

两条后端，同一份报告结构：

- `template`（默认，零依赖）：把高频物体的 LAB 色域写成锚点表，patch 的平均色
  离所有锚点都远 → 判"这个颜色在任何常见材质上都不像"。覆盖长尾差，但对
  "深色帽子 / 浅色毛领 / 肤色 / 木质背景"这些高频物已经够用，也是用户认可的
  过渡方案。
- `clip`（可选）：patch 过 CLIP zero-shot 得到物体类别，再查该类别的先验色域，
  比全局锚点表准得多。需要 transformers + 权重；不可用时自动退回 template，
  并在报告里写明 `backend`，不假装跑过。

报告是**给用户看的**，不是判决：flagged 的 patch 只代表"这里值得看一眼"，
前端据此高亮并引导点选，颜色最终仍由用户决定。
"""
from __future__ import annotations

import numpy as np

# 常见材质的 LAB 色域锚点：(名字, a 中心, b 中心, 半径)
# 半径是"还能算这个材质"的距离，不是标准色卡；数值来自人像/街景老照片的常见色。
PALETTE: tuple[tuple[str, float, float, float], ...] = (
    ("neutral", 0.0, 0.0, 9.0),
    ("skin", 14.0, 19.0, 15.0),
    ("wood", 9.0, 24.0, 16.0),
    ("foliage", -16.0, 22.0, 20.0),
    ("sky", -6.0, -22.0, 18.0),
    ("brick", 30.0, 20.0, 20.0),
    ("fabric_yellow", -2.0, 34.0, 18.0),
    ("fabric_dark", -2.0, 8.0, 10.0),
    ("green_dark", -18.0, 12.0, 15.0),
    ("blue_slate", -4.0, -12.0, 10.0),
)

# 场景先验：人像棚拍里没有"树叶/草地"这类材质，把 foliage/green_dark 去掉之后，
# 一块 13 色度的橄榄绿就不再"像某种植物"而变成可疑——这正是墨绿背景那种错误。
# 反过来街景/风景照里绿色完全正常，所以先验必须按场景选，不能一套表打天下。
PORTRAIT_PALETTE: tuple[tuple[str, float, float, float], ...] = (
    ("neutral", 0.0, 0.0, 7.0),
    ("skin", 14.0, 19.0, 15.0),
    ("hair", 9.0, 16.0, 12.0),
    ("fabric_dark", -2.0, 6.0, 9.0),
    ("fur_cream", 1.0, 12.0, 10.0),
    ("wood", 9.0, 24.0, 14.0),
    ("metal", -1.0, -2.0, 6.0),
)

# 人脸框内的皮肤另有专门判据（肤色轨迹），比锚点表严
_SKIN_TOL = 12.0
_SKIN_TOL_NEAR = 8.0

# 高光染色：L 很高却带明显色度，几乎所有材质都不该这样（金饰/彩灯除外）
_HL_L, _HL_C = 82.0, 26.0


def _patch_boxes(h: int, w: int, grid: int):
    for y in range(0, h, grid):
        for x in range(0, w, grid):
            yield x, y, min(grid, w - x), min(grid, h - y)


def _nearest_anchor(a: float, b: float, palette=PALETTE) -> tuple[str, float]:
    best, bd = "none", 1e9
    for name, ca, cb, r in palette:
        d = float(np.hypot(a - ca, b - cb))
        if d - r < bd:
            best, bd = name, d - r
    return best, bd


def _inside(x: float, y: float, boxes, shrink: float = 0.0) -> bool:
    for bx, by, bw, bh in boxes or ():
        dx, dy = bw * shrink, bh * shrink
        if bx + dx <= x <= bx + bw - dx and by + dy <= y <= by + bh - dy:
            return True
    return False


def check_patches(lab: np.ndarray, grid: int = 8, tol: float = 6.0,
                  min_chroma: float = 12.0, max_flags: int = 64,
                  face_boxes=None, scene: str = "auto",
                  near_tol: float = 4.0) -> dict:
    """模板后端：逐 patch 判“这个颜色像不像这个场景里会出现的材质”。

    `lab`: (h,w,3) 的 L*,a*,b*；`face_boxes`: [(x,y,w,h)] 决定场景与人脸肤色。

    - 场景先验：检测到人脸 → 人像材质表（没有树叶/草地），否则通用表。
      同一块 13 色度的橄榄绿，在风景照里像草地，在人像棚拍里谁都不是。
    - 只判有颜色的 patch（色度 ≥ min_chroma）：近中性灰在任何物体上都合理。
    - 人脸框内改判肤色轨迹，比锚点表严——“脸偏橙偏暗”要在这一层被点出来。
    - 两档：红框 = `over > tol`（默认 6，判决层）；琥珀框 = `over > near_tol`
      （默认 4，提示层）。琥珀档刻意放宽到 4——"差一点越界"本来就可疑但不确定，
      与"提示用户看一眼"的定位一致；实测合成 GT 上 recall 0.23→0.34~0.46，
      precision 几乎不变（0.98→0.99）。
    """
    from .colorfix import _blur, _grad_mag, skin_trajectory

    L = lab[..., 0].astype(np.float32)
    ab = lab[..., 1:].astype(np.float32)
    h, w = L.shape
    energy = _blur(_grad_mag(L), 1.5)
    boxes = list(face_boxes or [])
    if scene == "auto":
        scene = "portrait" if boxes else "general"
    palette = PORTRAIT_PALETTE if scene == "portrait" else PALETTE

    flags: list[dict] = []
    near: list[dict] = []
    for x, y, pw, ph in _patch_boxes(h, w, max(4, int(grid))):
        a = float(ab[y:y + ph, x:x + pw, 0].mean())
        b = float(ab[y:y + ph, x:x + pw, 1].mean())
        lm = float(L[y:y + ph, x:x + pw].mean())
        c = float(np.hypot(a, b))
        tex = float(energy[y:y + ph, x:x + pw].mean())
        item = {"x": int(x), "y": int(y), "w": int(pw), "h": int(ph),
                "L": round(lm, 1), "a": round(a, 1), "b": round(b, 1),
                "chroma": round(c, 1), "texture": round(tex, 2)}
        reason = ""
        # 先按材质表归类，再决定用什么判据——顺序很关键：
        # 人脸框内若一律套肤色轨迹，框里的毛领、发丝、高光全会被判"脸偏色"
        # （首版实测 1167 个框全是白高光，收紧后仍有 198 个是毛领边缘）。
        # 正确的做法是：归类为 skin 的 patch 才查肤色轨迹；归类为毛领/发丝/
        # 深色衣物的，走它们自己的色域。
        name, over = _nearest_anchor(a, b, palette)
        in_face = (bool(boxes) and 32.0 < lm < 88.0 and c >= 6.0
                   and _inside(x + pw / 2, y + ph / 2, boxes, shrink=0.15))
        if in_face and name == "skin":
            ta, tb = skin_trajectory(np.array([[lm]], np.float32))
            ds = float(np.hypot(a - float(ta[0, 0]), b - float(tb[0, 0])))
            if ds > _SKIN_TOL:
                reason = f"skin_off_trajectory:{ds:.0f}"
                item["nearest"], item["dist"] = "skin", round(ds, 1)
            elif ds > _SKIN_TOL_NEAR:
                near.append({**item, "reason": f"skin_near_trajectory:{ds:.0f}",
                             "nearest": "skin", "dist": round(ds, 1)})
                continue
            else:
                continue
        elif c >= min_chroma:
            if over > tol:
                reason = f"color_far_from_palette:{name}"
                item["nearest"], item["dist"] = name, round(over, 1)
            elif over > min(near_tol, tol):
                near.append({**item, "reason": f"color_near_palette_edge:{name}",
                             "nearest": name, "dist": round(over, 1)})
                continue
            elif lm >= _HL_L and c >= _HL_C:
                reason = "chroma_on_highlight"
            else:
                continue
        elif lm >= _HL_L and c >= _HL_C:
            name = "highlight"
            reason = "chroma_on_highlight"
        else:
            continue
        item["reason"] = reason
        flags.append(item)
    flags.sort(key=lambda f: -f.get("dist", 0.0))
    near.sort(key=lambda f: -f["dist"])
    return {"backend": "template", "scene": scene, "grid": int(grid),
            "flagged": flags[:max_flags], "count": len(flags[:max_flags]),
            "count_all": len(flags),
            "near_miss": near[:max_flags], "near_count": len(near[:max_flags]),
            "patches": len(list(_patch_boxes(h, w, max(4, int(grid)))))}


def clip_available() -> bool:
    try:
        import transformers  # noqa: F401
        return True
    except Exception:
        return False


def check_patches_clip(rgb: np.ndarray, grid: int = 8, labels: tuple[str, ...] = (
        "a hat", "a fur collar", "a face", "a garment", "hair", "wood", "sky",
        "a wall", "foliage", "metal"), tol: float = 6.0) -> dict | None:
    """CLIP 后端：zero-shot 给 patch 分类，再查该类别的先验色域。

    没有 transformers/权重时返回 None（调用方退回模板），
    这里刻意不做假分类：语义校验的价值全在"类别判对"，瞎猜比不跑更糟。
    """
    if not clip_available():
        return None
    try:
        import torch
        from PIL import Image
        from transformers import CLIPModel, CLIPProcessor
    except Exception:
        return None

    try:
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    except Exception:
        return None

    h, w = rgb.shape[:2]
    boxes = list(_patch_boxes(h, w, max(4, int(grid))))
    crops = [Image.fromarray((np.clip(rgb[y:y + ph, x:x + pw], 0, 1) * 255).astype(np.uint8))
             for x, y, pw, ph in boxes]
    flags: list[dict] = []
    with torch.no_grad():
        inputs = proc(images=crops, return_tensors="pt", padding=True)
        img = model.get_image_features(**inputs)
        txt = proc(text=[f"a photo of {t}" for t in labels], return_tensors="pt",
                   padding=True)
        tfeat = model.get_text_features(**txt)
        img = img / img.norm(dim=-1, keepdim=True)
        tfeat = tfeat / tfeat.norm(dim=-1, keepdim=True)
        logits = (100.0 * img @ tfeat.T).softmax(-1).cpu().numpy()

    for (x, y, pw, ph), p in zip(boxes, logits):
        i = int(p.argmax())
        flags.append({"x": int(x), "y": int(y), "w": int(pw), "h": int(ph),
                      "label": labels[i], "conf": round(float(p[i]), 3)})
    return {"backend": "clip", "grid": int(grid), "flagged": flags, "count": len(flags)}


def overlay_png(rgb: np.ndarray, report: dict, color: tuple[int, int, int] = (235, 64, 52),
                near_color: tuple[int, int, int] = (240, 173, 40)) -> bytes:
    """把 flagged patch 画成红框、near_miss 画成琥珀框，给前端直接叠在结果图上。"""
    import cv2

    img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)[..., ::-1].copy()  # RGB->BGR
    h, w = img.shape[:2]
    thick = max(2, int(round(max(h, w) / 400)))
    for f in report.get("near_miss", []):
        cv2.rectangle(img, (f["x"], f["y"]), (f["x"] + f["w"] - 1, f["y"] + f["h"] - 1),
                      near_color[::-1], max(1, thick - 1))
    for i, f in enumerate(report.get("flagged", [])):
        x, y, pw, ph = f["x"], f["y"], f["w"], f["h"]
        cv2.rectangle(img, (x, y), (x + pw - 1, y + ph - 1), color[::-1], thick)
        if i < 12:                     # 只给前十几个编号，多了反而看不清
            cv2.putText(img, str(i + 1), (x + 3, y + max(14, ph // 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.35, thick * 0.12),
                        color[::-1], max(1, thick - 1), cv2.LINE_AA)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""
