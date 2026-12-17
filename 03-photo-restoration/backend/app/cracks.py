"""几何判据的裂纹候选检测：只认「长、直、低饱和亮线、两侧对称变暗」的结构。

和 `stages._scratch_mask` 的强度/形态阈值互补：深色衣料上的低对比裂纹过不了
强度阈值（暗底上的细亮线，对比度只有 10 个 L* 单位左右），但几何上非常突出——
跨度超过短边 30%、近直线；而且它是**脊**：亮线两侧同时在 4px 外变暗。
衣褶、砖缝、毛领这类结构要么是单侧阶跃（对称性低），要么是周期网格（平行邻线多）。

输出是「候选」（折线 + 定量的 pass_ratio / sym / rms），不是自动掩码：
本仓库实测负样本误检率后选择「只提示、用户点确认」模式（见 scripts/diag_crack.py）。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .lab import rgb_to_l

TOPHAT_K = 11       # 白顶帽椭圆核：大于细线宽度即可，方向无关
TOPHAT_THR = 6.0    # 顶帽响应阈值（L* 0..255 单位）
SIDE = 4.0          # 「两侧」取脊线外 ±4px
CON_THR = 4.0       # 两侧各自至少比峰暗 4 个 L* 单位
SYM_POINT = 0.50    # 单点两侧对称比 min/max 下限
SYM_MED = 0.72      # 整条线对称比中位数下限（真裂纹 ~0.8-0.92；衣褶/砖缝 ~0.6-0.7）
SAT_MAX = 0.35      # 脊线平均饱和度上限
PASS_MIN = 0.55     # 通过采样比例下限
RUN_MIN = 0.15      # 最长连续通过段 / 总采样数（衣褶/毛领是零散亮点，连续段很短）
RMS_MAX = 2.5       # 脊线中心到拟合直线的偏移残差 RMS（px）


@dataclass
class CrackCandidate:
    id: int
    points: list[list[int]]      # [[x0, y0], [x1, y1]] 线段端点（已裁进画幅内）
    span: float                  # 跨度（px）
    span_ratio: float            # 跨度 / 短边
    straight_rms: float          # 脊线中心偏移线性拟合残差 RMS（px）
    pass_ratio: float            # 沿线采样通过「亮脊 + 两侧对称 + 低饱和」的比例
    run_ratio: float             # 最长连续通过段占比
    sym: float                   # 通过采样的对称比中位数
    contrast: float              # 通过采样的最小侧对比度中位数（L* 0..255）
    sat: float                   # 脊线平均饱和度（0..1）

    def to_json(self) -> dict:
        return asdict(self)


def _fit_line_pts(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = P.mean(0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    d = Vt[0].astype(np.float32)
    n = np.array([-d[1], d[0]], np.float32)
    return c.astype(np.float32), d, n


def _sample(arr: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.remap(arr.astype(np.float32), x.astype(np.float32).reshape(-1, 1),
                     y.astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).ravel()


def _tophat(gray: np.ndarray) -> np.ndarray:
    import cv2

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (TOPHAT_K, TOPHAT_K))
    return gray - cv2.morphologyEx(gray.astype(np.uint8), cv2.MORPH_OPEN, k).astype(np.float32)


def eval_line(gray: np.ndarray, sat: np.ndarray, top: np.ndarray, c: np.ndarray,
              d: np.ndarray, n: np.ndarray, t0: float, t1: float, step: float = 2.0,
              sym_point: float = SYM_POINT, sat_max: float = SAT_MAX,
              con_thr: float = CON_THR, tophat_thr: float = TOPHAT_THR) -> dict:
    """沿 c+t·d (t∈[t0,t1]) 逐点测脊线特征。"""
    ts = np.arange(t0 + 3, t1 - 3, step, dtype=np.float32)
    if len(ts) < 8:
        return {"pass_ratio": 0.0, "run_ratio": 0.0, "sym": 0.0, "contrast": 0.0,
                "sat": 1.0, "off_rms": 99.0, "neighbor": 1.0, "n": int(len(ts)), "ok": 0}
    P = c[None, :] + ts[:, None] * d[None, :]

    # 1) 先用顶帽响应在法向 ±3.5px 内找脊线中心偏移，把线对到实际上
    offs = np.arange(-3.5, 3.51, 0.5, dtype=np.float32)
    tp = np.stack([_sample(top, P[:, 0] + o * n[0], P[:, 1] + o * n[1]) for o in offs], 1)
    peak_off = offs[np.argmax(tp, 1)]
    xs = P[:, 0] + peak_off * n[0]
    ys = P[:, 1] + peak_off * n[1]

    # 2) 在脊线中心处测亮度剖面：峰（±1.5 内）与两侧 ±SIDE 的落差
    po = np.arange(-6.0, 6.01, 0.5, dtype=np.float32)
    prof = np.stack([_sample(gray, xs + o * n[0], ys + o * n[1]) for o in po], 1)
    m = np.abs(po) <= 1.5
    ci = np.argmax(np.where(m[None, :], prof, -1e9), 1)
    rows = np.arange(len(ts))
    peak = prof[rows, ci]
    c_off = po[ci]

    def at(delta: float) -> np.ndarray:
        idx = np.clip(np.round((c_off + delta + 6.0) / 0.5).astype(int), 0, len(po) - 1)
        return prof[rows, idx]

    cl = peak - at(-SIDE)
    cr = peak - at(SIDE)
    con = np.minimum(cl, cr)
    sym = con / np.maximum(np.maximum(cl, cr), 1e-3)
    sv = _sample(sat, xs + c_off * n[0], ys + c_off * n[1])
    ok = (cl >= con_thr) & (cr >= con_thr) & (sym >= sym_point) & (sv <= sat_max)

    pass_ratio = float(ok.mean())
    best = cur = 0
    for v in ok:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    run_ratio = best / len(ok)

    # 3) 线性度：脊线中心（顶帽峰 + 亮峰微调）相对原直线的法向偏移做线性拟合
    o_tot = peak_off + c_off
    if ok.sum() >= 6:
        A = np.stack([ts[ok], np.ones(int(ok.sum()), np.float32)], 1)
        coef, *_ = np.linalg.lstsq(A, o_tot[ok], rcond=None)
        res = o_tot[ok] - A @ coef
        off_rms = float(np.sqrt(np.mean(res ** 2)))
    else:
        off_rms = 99.0

    # 4) 平行邻线比例：法向 ±[12..44] px 是否还有脊（砖缝 / 条纹是周期结构）
    nb = []
    for dd in list(range(12, 45, 4)) + list(range(-44, -11, 4)):
        nb.append(_sample(top, P[:, 0] + dd * n[0], P[:, 1] + dd * n[1]) > tophat_thr)
    neighbor = float(np.stack(nb, 1).mean())
    return {"pass_ratio": round(pass_ratio, 3), "run_ratio": round(run_ratio, 3),
            "sym": round(float(np.median(sym[ok])), 3) if ok.any() else 0.0,
            "contrast": round(float(np.median(con[ok])), 1) if ok.any() else 0.0,
            "sat": round(float(sv.mean()), 3), "off_rms": round(off_rms, 2),
            "neighbor": round(neighbor, 3), "n": int(len(ts)), "ok": int(ok.sum())}


def _merge_segments(segs: np.ndarray, h: int, w: int, angle_tol: float = 3.0,
                    rho_tol: float = 7.0, gap_ratio: float = 0.12) -> list[dict]:
    """把 Hough 线段按 (theta, rho) 聚类并合并共线段。"""
    items = []
    for x1, y1, x2, y2 in segs:
        dx, dy = x2 - x1, y2 - y1
        L = float(np.hypot(dx, dy))
        if L < 1:
            continue
        th = float(np.arctan2(dy, dx)) % np.pi
        rho = float(-x1 * np.sin(th) + y1 * np.cos(th))
        items.append({"th": th, "rho": rho, "p": np.array([[x1, y1], [x2, y2]], np.float32)})
    items.sort(key=lambda s: s["th"])
    clusters: list[list[dict]] = []
    for it in items:
        placed = False
        for cl in clusters:
            ref = cl[0]
            dth = abs(it["th"] - ref["th"])
            dth = min(dth, np.pi - dth)
            if dth > np.radians(angle_tol):
                continue
            rho_i = float(-it["p"][0, 0] * np.sin(ref["th"]) + it["p"][0, 1] * np.cos(ref["th"]))
            if abs(rho_i - ref["rho"]) > rho_tol:
                continue
            cl.append(it)
            placed = True
            break
        if not placed:
            clusters.append([it])

    out = []
    max_gap = gap_ratio * min(h, w)
    for cl in clusters:
        P = np.concatenate([it["p"] for it in cl], 0)
        c, d, n = _fit_line_pts(P)
        iv = []
        for it in cl:
            tt = (it["p"] - c) @ d
            iv.append((float(tt.min()), float(tt.max())))
        iv.sort()
        merged = [list(iv[0])]
        for a, b in iv[1:]:
            if a - merged[-1][1] <= max_gap:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        for a, b in merged:
            if b - a < 8:
                continue
            out.append({"c": c, "d": d, "n": n, "t0": a, "t1": b})
    return out


def _clip_to_box(c: np.ndarray, d: np.ndarray, t0: float, t1: float,
                 x0: float, y0: float, x1: float, y1: float) -> tuple[float, float] | None:
    """把线段裁进 [x0,x1]×[y0,y1]（Liang–Barsky）。"""
    dx, dy = float(d[0]), float(d[1])
    p = [-dx, dx, -dy, dy]
    q = [c[0] - x0, x1 - c[0], c[1] - y0, y1 - c[1]]
    u0, u1 = t0, t1
    for pi, qi in zip(p, q):
        if abs(pi) < 1e-9:
            if qi < 0:
                return None
            continue
        r = qi / pi
        if pi < 0:
            u0 = max(u0, r)
        else:
            u1 = min(u1, r)
    if u1 - u0 < 1:
        return None
    return u0, u1


def _same_line(a: dict, b: dict, ang_tol: float = 6.0, dist_tol: float = 8.0) -> bool:
    """两条候选是否同一条线（角度接近、端点都落在对方直线附近、投影有重叠）。"""
    pa = np.array(a["points"], np.float32); pb = np.array(b["points"], np.float32)
    da = pa[1] - pa[0]; da = da / (np.linalg.norm(da) + 1e-6)
    db = pb[1] - pb[0]; db = db / (np.linalg.norm(db) + 1e-6)
    if abs(float(da @ db)) < np.cos(np.radians(ang_tol)):
        return False
    na = np.array([-da[1], da[0]], np.float32)
    # b 的两端到 a 所在直线的距离：一端贴近、另一端不太远即可（同一条裂纹被 Hough
    # 截成两段时，远端常偏出十来个像素，不能用“两端都 ≤ dist_tol”卡死）
    d0 = abs(float((pb[0] - pa[0]) @ na))
    d1 = abs(float((pb[1] - pa[0]) @ na))
    if min(d0, d1) > dist_tol or max(d0, d1) > 2.2 * dist_tol:
        return False
    # 沿 a 方向投影的重叠
    ta = sorted([0.0, float((pa[1] - pa[0]) @ da)])
    tb = sorted([float((pb[0] - pa[0]) @ da), float((pb[1] - pa[0]) @ da)])
    ov = min(ta[1], tb[1]) - max(ta[0], tb[0])
    short = min(ta[1] - ta[0], tb[1] - tb[0])
    return ov > 0.4 * short


def detect_cracks(rgb: np.ndarray, min_span_ratio: float = 0.30, min_pass: float = PASS_MIN,
                  min_run: float = RUN_MIN, min_sym: float = SYM_MED,
                  max_rms: float = RMS_MAX, border: int | None = None,
                  sym_point: float = SYM_POINT, sat_max: float = SAT_MAX,
                  con_thr: float = CON_THR, tophat_thr: float = TOPHAT_THR) -> dict:
    """检测疑似裂纹，返回 {"candidates": [...], "mask": HxW uint8, "n": int}。

    阈值全部以默认常量（模块顶部）为准；显式参数只给阈值敏感性分析脚本用，
    生产路径（stage_preprocess）不传这些参数，保持默认 0.50 / 0.55 / 0.72。
    """
    import cv2

    h, w = rgb.shape[:2]
    min_side = min(h, w)
    gray = np.clip(rgb_to_l(rgb) * 2.55, 0, 255).astype(np.float32)
    rgbm = rgb.max(-1)
    sat = (rgbm - rgb.min(-1)) / np.maximum(rgbm, 1e-3)
    top = _tophat(gray)
    ridge = (top > tophat_thr).astype(np.uint8)

    if border is None:
        border = max(10, int(round(0.025 * min_side)))
    if h > 4 * border and w > 4 * border:
        # 去掉四周相框带：老照片白框/黑框边缘不是裂纹
        ridge[:border, :] = 0
        ridge[-border:, :] = 0
        ridge[:, :border] = 0
        ridge[:, -border:] = 0

    min_span = min_span_ratio * min_side
    min_len = max(20, int(0.15 * min_side))
    lines = cv2.HoughLinesP(ridge * 255, 1, np.pi / 360, threshold=max(16, min_len // 2),
                            minLineLength=min_len, maxLineGap=max(8, int(0.05 * min_side)))
    if lines is None:
        return {"candidates": [], "mask": np.zeros((h, w), np.uint8), "n": 0}

    clusters = _merge_segments(lines.reshape(-1, 4).astype(np.float32), h, w)
    ys, xs = np.nonzero(ridge)
    cands: list[CrackCandidate] = []
    for cl in clusters:
        c, d, n = cl["c"], cl["d"], cl["n"]
        if cl["t1"] - cl["t0"] < 0.15 * min_side:
            continue
        # 收拢附近脊线像素精修直线（Hough 只给近似位置；允许 ±5px 带宽）
        near = np.abs((xs - c[0]) * n[0] + (ys - c[1]) * n[1]) <= 5.0
        if near.sum() < 20:
            continue
        P = np.stack([xs[near], ys[near]], 1).astype(np.float32)
        t = (P - c) @ d
        P = P[(t >= cl["t0"] - 2) & (t <= cl["t1"] + 2)]
        if len(P) < 20:
            continue
        c2, d2, n2 = _fit_line_pts(P)
        t2 = (P - c2) @ d2
        t0, t1 = float(t2.min()), float(t2.max())
        if t1 - t0 < min_span:
            continue
        # 沿精修后的直线做脊线特征测量（eval_line 自带 ±3.5px 的脊线对齐）
        st = eval_line(gray, sat, top, c2, d2, n2, t0, t1,
                       sym_point=sym_point, sat_max=sat_max, con_thr=con_thr, tophat_thr=tophat_thr)
        if st["off_rms"] <= max_rms and st["ok"] >= 6:
            # 用对齐后的脊线点重新拟合一次直线，再裁进画幅
            ts = np.arange(t0 + 3, t1 - 3, 2.0, dtype=np.float32)
            Pts = c2[None, :] + ts[:, None] * d2[None, :]
            offs = np.arange(-3.5, 3.51, 0.5, dtype=np.float32)
            tp = np.stack([_sample(top, Pts[:, 0] + o * n2[0], Pts[:, 1] + o * n2[1]) for o in offs], 1)
            peak_off = offs[np.argmax(tp, 1)]
            Pn = Pts + peak_off[:, None] * n2[None, :]
            # 只用通过点拟合，去掉被遮挡/断掉的位置
            c3, d3, n3 = _fit_line_pts(Pn)
            t3 = (Pn - c3) @ d3
            a0, b0 = float(t3.min()), float(t3.max())
            # 端点若贴边框（裂纹常从边缘开始），裁进 margin 内而不是直接丢弃
            clipped = _clip_to_box(c3, d3, a0, b0, border, border, w - 1 - border, h - 1 - border)
            if clipped is None:
                continue
            ta, tb = clipped
            if tb - ta < min_span:
                continue
            c4, d4, n4 = c3, d3, n3
            st = eval_line(gray, sat, top, c4, d4, n4, ta, tb,
                           sym_point=sym_point, sat_max=sat_max, con_thr=con_thr, tophat_thr=tophat_thr)
            if st["off_rms"] > max_rms:
                continue
            if st["pass_ratio"] < min_pass or st["run_ratio"] < min_run or st["sym"] < min_sym:
                continue
            if st["sat"] > sat_max:
                continue
            pa = c4 + ta * d4
            pb = c4 + tb * d4
            span = tb - ta
            cands.append(CrackCandidate(
                id=0, points=[[int(round(pa[0])), int(round(pa[1]))], [int(round(pb[0])), int(round(pb[1]))]],
                span=round(float(span), 1), span_ratio=round(float(span / min_side), 3),
                straight_rms=st["off_rms"], pass_ratio=st["pass_ratio"], run_ratio=st["run_ratio"],
                sym=st["sym"], contrast=st["contrast"], sat=st["sat"]))

    # 去重：同一条裂纹可能被多组 Hough 线重复召回，保留通过率最高的一条
    cands.sort(key=lambda c: (-c.pass_ratio, -c.span))
    kept: list[CrackCandidate] = []
    for c in cands:
        if any(_same_line(c.to_json(), k.to_json()) for k in kept):
            continue
        kept.append(c)
    for i, c in enumerate(kept):
        c.id = i

    mask = np.zeros((h, w), np.uint8)
    # 掩码带宽 MASK_WIDTH：候选是直线拟合，裂纹亮脊常有 ±5px 摆动（off_rms 允许到 2.5，
    # 两端更大），且候选端点被裁在画幅内边界、裂纹实际还往边外延伸十几到几十像素。
    # 离线扫宽（LaMa 单步，带内 top-hat>12 残留比例）：13px 0.0173 / 17px 0.0114 /
    # 21px 0.0040 / 25px 0.0027 → 取 21px 并把两端沿线延到画幅外（dilate 后总宽 ~25px）。
    for c in kept:
        q0, q1 = extend_to_bounds(c.points[0], c.points[1], w, h)
        cv2.line(mask, tuple(q0), tuple(q1), 255, MASK_WIDTH, cv2.LINE_AA)
    mask = (mask > 64).astype(np.uint8) * 255
    return {"candidates": [c.to_json() for c in kept], "mask": mask, "n": len(kept)}


MASK_WIDTH = 21   # 裂纹修复掩码线段宽度（像素）；前端确认接口也用同一值


def extend_to_bounds(p0, p1, w: int, h: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """把线段 p0→p1 沿自身方向延长到画幅边界 [0,w-1]×[0,h-1] 上（两端都延）。

    候选端点被 _clip_to_box 裁在 border 内边界，而裂纹本身常继续延伸到像幅边缘；
    不延长的话端点外那截亮裂纹留在掩码外，修完仍能看到残留。
    """
    a = np.array(p0, np.float64)
    d = np.array(p1, np.float64) - a
    L = float(np.hypot(d[0], d[1]))
    if L < 1e-6:
        return (tuple(int(v) for v in p0), tuple(int(v) for v in p1))
    d = d / L

    def reach(a0, b0, da, db, lo_x, hi_x, lo_y, hi_y):
        t_hi = 1e9
        if da > 1e-9:
            t_hi = min(t_hi, (hi_x - a0) / da)
        elif da < -1e-9:
            t_hi = min(t_hi, (lo_x - a0) / da)
        if db > 1e-9:
            t_hi = min(t_hi, (hi_y - b0) / db)
        elif db < -1e-9:
            t_hi = min(t_hi, (lo_y - b0) / db)
        return max(t_hi, 0.0)

    fwd = reach(a[0], a[1], d[0], d[1], 0.0, w - 1.0, 0.0, h - 1.0)
    b = np.array(p1, np.float64)
    back = reach(b[0], b[1], -d[0], -d[1], 0.0, w - 1.0, 0.0, h - 1.0)
    q1 = a + d * fwd
    q0 = b - d * back
    return ((int(round(q0[0])), int(round(q0[1]))), (int(round(q1[0])), int(round(q1[1]))))


def overlay_candidates(rgb: np.ndarray, candidates: list[dict]) -> np.ndarray:
    """在 RGB(0..1) 上画候选裂纹（橙色 5px 线 + 编号），用于前端「疑似裂纹」图层。"""
    import cv2

    vis = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)[..., ::-1].copy()
    for c in candidates:
        p0, p1 = tuple(int(v) for v in c["points"][0]), tuple(int(v) for v in c["points"][1])
        cv2.line(vis, p0, p1, (0, 140, 255), 5, cv2.LINE_AA)
        mid = ((p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2)
        cv2.circle(vis, mid, 14, (0, 140, 255), -1, cv2.LINE_AA)
        cv2.putText(vis, str(c["id"] + 1), (mid[0] - 5, mid[1] + 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0