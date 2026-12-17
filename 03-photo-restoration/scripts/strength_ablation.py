"""strength=0.2 vs 0.85 的并排消融图（Vilma）：证明 0.85 是评估过的选择。

取 Vilma 的 colorize ab（低分辨率）与 sr 的 L_h，用**当前 composite 全部参数**（dead_min=5 等）
只改 blotch_strength：0.0（无抑制）/ 0.2（墨绿块刚好中和）/ 0.85（默认，旋到暖锚点）。
输出 demo_web/strength_0.2_vs_0.85.png（三联图）+ 差值统计。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import cv2
import numpy as np

from app.colorfix import confidence_map, suppress_blotches
from app.config import Settings, default_params
from app.db import DB
from app.guided import guided_upsample_ab
from app.lab import lab_to_rgb, rgb_to_lab
from app.metrics import delta_e_00
from app.storage import ArtifactStore

CFG = default_params()["composite"]
STRENGTHS = [0.0, 0.2, 0.85]
LABELS = ["no suppression (0.0)", "strength 0.2 (blob neutralised)", "strength 0.85 (default, rotated to warm anchor)"]


def find_vilma(db: DB, store: ArtifactStore):
    rows = db.q("select id, source_key from tasks order by rowid desc", fetch="all")
    for r in rows:
        try:
            if store.meta(r["source_key"]).get("filename") == "vilma.jpg":
                return r["id"]
        except Exception:
            continue
    raise SystemExit("no vilma task")


def main():
    s = Settings(data_dir=ROOT / "data"); s.ensure()
    db = DB(s.resolved_db_url); store = ArtifactStore(s.artifact_dir)
    tid = find_vilma(db, store)
    cz = db.latest_done(tid, "colorize")["output_key"]
    sr = db.latest_done(tid, "sr")["output_key"]
    ab_low = store.get(cz, "ab").astype(np.float32)
    L_low = store.get(cz, "l_low").astype(np.float32)
    L_h = store.get(sr, "L_h").astype(np.float32)

    conf, parts, aux = confidence_map(
        L_low, ab_low,
        edge_ref=CFG["conf_edge"], tau=CFG["conf_tau"], sat_ref=CFG["conf_sat"],
        med_k=CFG["conf_med"], flat_gain=CFG["conf_flat_gain"],
        pal_w=CFG["conf_hue_opp"], seam_w=CFG["conf_seam"], white_w=CFG["conf_white"],
        seam_sigma=CFG["conf_seam_sigma"], skin_protect=CFG["conf_skin_protect"],
        hue_multi=CFG["blotch_hue_multi"], peak_k=CFG["hue_peaks"],
        bc_thresh=CFG["hue_bc_thresh"], dead_min=CFG["hue_dead_min"], return_aux=True)
    print("vilma composite meta:", {k: parts[k] for k in ("a_ref", "b_ref", "bc", "multi_peak", "low_ratio")})

    panels = []
    rgbs = {}
    for stg in STRENGTHS:
        strength = stg * (0.4 if parts["multi_peak"] else 1.0)
        hue_lock = 0.0 if parts["multi_peak"] else CFG["blotch_hue_lock"]
        ab_fix = suppress_blotches(ab_low, conf, strength=strength,
                                   sigma_ratio=CFG["blotch_sigma"], neutral_w=CFG["blotch_neutral"],
                                   hue_opp=aux["hue_opp"], neutral_hue=CFG["blotch_neutral_hue"],
                                   hue_anchor=aux["anchor"], hue_lock=hue_lock,
                                   neutral_skip=CFG["hue_neutral_skip"])
        ab_h = guided_upsample_ab(L_h, ab_fix, radius=16, eps=1e-4)
        rgb = lab_to_rgb(np.concatenate([L_h[..., None], ab_h], -1))
        rgbs[stg] = rgb
        panels.append(rgb)

    # 差值统计：0.2 vs 0.85
    d = delta_e_00(rgb_to_lab(rgbs[0.2]), rgb_to_lab(rgbs[0.85]))
    print(f"ΔE00(0.2 vs 0.85): mean {float(d.mean()):.2f}  p95 {float(np.percentile(d, 95)):.2f}  "
          f"max {float(d.max()):.2f}  frac>2 {float((d > 2).mean()) * 100:.2f}%  frac>5 {float((d > 5).mean()) * 100:.2f}%")
    print(f"mean chroma: " + "  ".join(
        f"s={s0}: {float(np.hypot(rgb_to_lab(rgbs[s0])[..., 1], rgb_to_lab(rgbs[s0])[..., 2]).mean()):.2f}" for s0 in STRENGTHS))

    # 三联图：每格缩到 560 宽
    H, W = panels[0].shape[:2]
    tw = 560
    th = int(H * tw / W)
    gap = 14
    bar = 34
    canvas = np.full((th + bar, tw * 3 + gap * 2, 3), 30, np.uint8)
    for i, p in enumerate(panels):
        small = cv2.resize(p, (tw, th), interpolation=cv2.INTER_AREA)
        x0 = i * (tw + gap)
        canvas[bar:, x0:x0 + tw] = cv2.cvtColor((np.clip(small, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.putText(canvas, LABELS[i], (x0 + 6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 1, cv2.LINE_AA)
    out = ROOT / "demo_web" / "strength_0.2_vs_0.85.png"
    cv2.imwrite(str(out), canvas)
    print("wrote", out)


if __name__ == "__main__":
    main()