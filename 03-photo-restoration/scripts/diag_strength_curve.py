"""strength 曲线：x = washout，y = 注入墨绿块的 a* 回弹，参数 = blotch_strength。

诊断已说明合成 GT 上的 washout 主体来自 DDColor 本身色度偏低（GT 色度 ~51 vs 输出 ~24），
所以这条曲线看的是**抑制的边际代价**：strength 往哪加时，绿斑被压下去而 washout 还没抬头。
分别在 dead_min=0 / 5 下画，检验死区下限是否让 washout 这一侧更平。

用法（真机需 PHOTO_REAL=1；命中已有 colorize/sr 缓存，秒级）：
    python scripts/diag_strength_curve.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

import run_eval as E
from app.config import Settings, default_params
from app.colorfix import confidence_map, suppress_blotches
from app.db import DB
from app.guided import guided_upsample_ab
from app.lab import lab_to_rgb, rgb_to_lab
from app.stages import make_ctx
from app.storage import ArtifactStore

CFG = default_params()["composite"]
STRENGTHS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]


def main():
    settings = Settings(data_dir=ROOT / "data")
    settings.ensure()
    db = DB(settings.resolved_db_url)
    store = ArtifactStore(settings.artifact_dir)
    ctx = make_ctx(db, store, default_params(), settings.data_dir)

    gt = E.procedural_gt(480, 360)
    png = E.degrade(gt, scale=2)
    tid, _, _, _, _ = E.run_chain(ctx, db, store, png, "curve_probe", {}, E.ORDERS["full"])

    cz = db.latest_done(tid, "colorize")["output_key"]
    sr = db.latest_done(tid, "sr")["output_key"]
    ab_low = store.get(cz, "ab").astype(np.float32)
    L_low = store.get(cz, "l_low").astype(np.float32)
    L_h = store.get(sr, "L_h").astype(np.float32)
    h1, w1 = L_low.shape

    # 在低分辨率网格上挑最平的 28x28 块注入墨绿（a=-11.2, b=9）
    bw = 28
    best = (1e9, 0, 0)
    for y in range(0, h1 - bw, 8):
        for x in range(0, w1 - bw, 8):
            s = float(L_low[y:y + bw, x:x + bw].std())
            if s < best[0]:
                best = (s, y, x)
    _, by, bx = best
    ab_inj = ab_low.copy()
    ab_inj[by:by + bw, bx:bx + bw, 0] = -11.2
    ab_inj[by:by + bw, bx:bx + bw, 1] = 9.0
    Hs, Ws = L_h.shape
    ys, xs = int(by * Hs / h1), int(bx * Ws / w1)
    ye, xe = int((by + bw) * Hs / h1), int((bx + bw) * Ws / w1)

    c_gt = np.hypot(*rgb_to_lab(gt)[..., 1:].transpose(2, 0, 1))
    colored = c_gt > 12.0

    print(f"blob@low=({by},{bx})  L_low std={best[0]:.2f}")
    print(f"{'dead_min':>8} {'strength':>8} {'washout':>8} {'blob_a':>7} {'blob_|ab|':>9}")
    out_lines = ["| dead_min | strength | washout | blob a* | blob |ab| |", "|---|---|---|---|---|"]
    for dead_min in (0.0, 5.0):
        conf, parts, aux = confidence_map(
            L_low, ab_inj,
            edge_ref=CFG["conf_edge"], tau=CFG["conf_tau"], sat_ref=CFG["conf_sat"],
            med_k=CFG["conf_med"], flat_gain=CFG["conf_flat_gain"],
            pal_w=CFG["conf_hue_opp"], seam_w=CFG["conf_seam"], white_w=CFG["conf_white"],
            seam_sigma=CFG["conf_seam_sigma"], skin_protect=CFG["conf_skin_protect"],
            hue_multi=CFG["blotch_hue_multi"], peak_k=CFG["hue_peaks"],
            bc_thresh=CFG["hue_bc_thresh"], dead_min=dead_min, return_aux=True)
        for s in STRENGTHS:
            strength = s * (0.4 if parts["multi_peak"] else 1.0)
            hue_lock = 0.0 if parts["multi_peak"] else CFG["blotch_hue_lock"]   # 与 stage 一致，不随 s 缩放
            ab_fix = suppress_blotches(ab_inj, conf, strength=strength,
                                       sigma_ratio=CFG["blotch_sigma"], neutral_w=CFG["blotch_neutral"],
                                       hue_opp=aux["hue_opp"], neutral_hue=CFG["blotch_neutral_hue"],
                                       hue_anchor=aux["anchor"], hue_lock=hue_lock)
            ab_h = guided_upsample_ab(L_h, ab_fix, radius=16, eps=1e-4)
            rgb = lab_to_rgb(np.concatenate([L_h[..., None], ab_h], -1))
            import cv2
            rgb_s = cv2.resize(rgb, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
            lab_p = rgb_to_lab(rgb_s)
            c_p = np.hypot(lab_p[..., 1], lab_p[..., 2])
            wash = float((c_p[colored] < 0.5 * c_gt[colored]).mean())
            # 绿斑指标取抑制后、上采样前的低分辨率 ab：guided 上采样会把注入的硬边块
            # 按 L 的局部方差重新摊开（L 几乎平的，a 系数被 cov/eps 放大），不代表抑制本身。
            ba = float(ab_fix[by:by + bw, bx:bx + bw, 0].mean())
            bc = float(np.hypot(ab_fix[by:by + bw, bx:bx + bw, 0], ab_fix[by:by + bw, bx:bx + bw, 1]).mean())
            print(f"{dead_min:>8} {s:>8} {wash:>8.4f} {ba:>7.2f} {bc:>9.2f}")
            out_lines.append(f"| {dead_min} | {s} | {wash:.4f} | {ba:.2f} | {bc:.2f} |")

    out = ROOT / "eval" / "results" / "strength_curve.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(out_lines), "utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()