"""诊断：washout 到底从哪来？

跑同一张合成退化图，比较三组：
  no_fix   blotch_fix=False（完全不做抑制）
  fix      blotch_fix=True（当前实现）
  strength0 等效 no_fix，用来确认 strength=0 是幂等的

对每组算 washout，并把 washout 像素按 colorize 输出的色度 |ab| 分桶，
同时看它们的 hue_opp / conf 以及 a_ref（死区 = 0.6|a_ref|+1 是否塌缩）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "eval"))

import cv2
import numpy as np

from app.config import Settings, default_params
from app.colorfix import confidence_map
from app.db import DB
from app.lab import rgb_to_lab
from app.orchestrator import advance, create_task, finalize, run_task_inline
from app.stages import make_ctx as _make_ctx
from app.storage import ArtifactStore


def build():
    import run_eval as R
    settings = Settings(data_dir=ROOT / "data")
    settings.ensure()
    db = DB(settings.resolved_db_url)
    store = ArtifactStore(settings.artifact_dir)
    ctx = _make_ctx(db, store, default_params(), settings.data_dir)
    return R, settings, db, store, ctx


def run(R, db, store, ctx, gt, overrides, tag):
    png = R.degrade(gt, scale=2)
    tid = create_task(db, store, png, f"diag_{tag}.png", overrides)
    advance(ctx, tid)
    run_task_inline(ctx, tid)
    finalize(ctx, tid)
    task = db.get_task(tid)
    pred = R.load_result(store, task["result_key"])
    col = db.latest_done(tid, "colorize")
    comp = db.latest_done(tid, "composite")
    ab_low = store.get(col["output_key"], "ab").astype(np.float32)
    L_low = store.get(col["output_key"], "l_low").astype(np.float32)
    conf = store.get(comp["output_key"], "conf").astype(np.float32)
    meta = store.meta(comp["output_key"]).get("confidence", {})
    return pred, ab_low, L_low, conf, meta


def washout_stats(gt, pred, ab_low, L_low, conf):
    lab_gt, lab_pred = rgb_to_lab(gt), rgb_to_lab(pred)
    c_gt = np.hypot(lab_gt[..., 1], lab_gt[..., 2])
    c_pred = np.hypot(lab_pred[..., 1], lab_pred[..., 2])
    h, w = pred.shape[:2]
    abl = cv2.resize(ab_low, (w, h), interpolation=cv2.INTER_LINEAR)
    c_abl = np.hypot(abl[..., 0], abl[..., 1])
    colored = c_gt > 12.0
    wash = colored & (c_pred < 0.5 * c_gt)

    out = {"washout": round(float(wash[colored].mean()), 4),
           "colored_ratio": round(float(colored.mean()), 4),
           "wash_px": int(wash.sum())}
    if wash.sum() == 0:
        return out, None

    # washout 像素：抑制前的色度 |ab| 分桶
    cw = c_abl[wash]
    bins = [0, 4, 8, 12, 16, 20, 30, 60]
    hist = np.histogram(cw, bins=bins)[0]
    out["wash_ab_bins"] = [f"{bins[i]}-{bins[i+1]}:{int(hist[i])}" for i in range(len(hist))]
    out["wash_c_low_pct"] = round(float((cw < 8).mean()) * 100, 1)   # 抑制前就 <8 的比例
    out["wash_conf_mean"] = round(float(conf[wash].mean()), 3)
    out["wash_a_low_mean"] = round(float(abl[..., 0][wash].mean()), 2)
    out["wash_b_low_mean"] = round(float(abl[..., 1][wash].mean()), 2)
    # 对照：全部 colored 像素的 |ab| 分桶
    ca = c_abl[colored]
    hist_a = np.histogram(ca, bins=bins)[0]
    out["all_ab_bins"] = [f"{bins[i]}-{bins[i+1]}:{int(hist_a[i])}" for i in range(len(hist_a))]
    out["all_c_low_pct"] = round(float((ca < 8).mean()) * 100, 1)
    return out, (abl, c_abl, wash, colored, lab_pred)


def main():
    R, settings, db, store, ctx = build()
    gt = R.procedural_gt(480, 360)

    print("=== 1) 同图三组对比 ===")
    results = {}
    for tag, ov in (("nofix", {"composite": {"blotch_fix": False}}),
                    ("fix", {})):
        pred, ab_low, L_low, conf, meta = run(R, db, store, ctx, gt, ov, tag)
        st, extra = washout_stats(gt, pred, ab_low, L_low, conf)
        results[tag] = (pred, ab_low, L_low, conf, meta, st)
        print(f"\n[{tag}] {json.dumps(st, ensure_ascii=False)}")
        print("  meta.confidence:", {k: meta.get(k) for k in
              ("a_ref", "b_ref", "peaks", "bc", "multi_peak", "hue_opp", "low_ratio",
               "blotch_strength", "hue_lock")})

    # 2) 死区塌缩检查：直接看 confidence_map 的中间量
    pred, ab_low, L_low, conf, meta, st = results["fix"]
    cfg = default_params()["composite"]
    c2, parts, aux = confidence_map(
        L_low, ab_low,
        edge_ref=cfg["conf_edge"], tau=cfg["conf_tau"], sat_ref=cfg["conf_sat"],
        med_k=cfg["conf_med"], flat_gain=cfg["conf_flat_gain"],
        pal_w=cfg["conf_hue_opp"], seam_w=cfg["conf_seam"], white_w=cfg["conf_white"],
        seam_sigma=cfg["conf_seam_sigma"], skin_protect=cfg["conf_skin_protect"],
        hue_multi=cfg["blotch_hue_multi"], peak_k=cfg["hue_peaks"],
        bc_thresh=cfg["hue_bc_thresh"], return_aux=True)
    print("\n=== 2) 死区是否塌缩 ===")
    print("  a_ref:", parts["a_ref"], " b_ref:", parts["b_ref"], " bc:", parts["bc"],
          " multi_peak:", parts["multi_peak"])
    print("  peaks:", parts["peaks"])
    print("  dead_zone ≈", round(0.6 * abs(parts["a_ref"]) + 1.0, 2))
    ho = aux["hue_opp"]
    print("  hue_opp>0.05 的像素占比:", round(float((ho > 0.05).mean()) * 100, 1), "%",
          " 均值:", round(float(ho.mean()), 4))
    # 被 hue_opp 判到的像素，它的色度有多低？
    sel = ho > 0.05
    if sel.any():
        cc = np.hypot(ab_low[..., 0], ab_low[..., 1])
        print("  hue_opp>0.05 像素的 colorize 色度: 中位", round(float(np.median(cc[sel])), 2),
              " p25", round(float(np.percentile(cc[sel], 25)), 2),
              " p75", round(float(np.percentile(cc[sel], 75)), 2))
        print("  其中 |ab|<8 的占比:", round(float((cc[sel] < 8).mean()) * 100, 1), "%")
        # 这些像素的 a 分布
        print("  hue_opp>0.05 像素的 a: 中位", round(float(np.median(ab_low[..., 0][sel])), 2),
              " b: 中位", round(float(np.median(ab_low[..., 1][sel])), 2))

    # 3) 在哪：washout 像素相对 GT 彩块的位置
    pred, ab_low, L_low, conf, meta, st = results["fix"]
    _, extra = washout_stats(gt, pred, ab_low, L_low, conf)
    abl, c_abl, wash, colored, lab_pred = extra
    ys, xs = np.nonzero(wash)
    print("\n=== 3) washout 像素位置 ===")
    print("  bbox x", xs.min(), xs.max(), "y", ys.min(), ys.max(),
          " 占图像", round(float(wash.mean()) * 100, 1), "%")
    print("  GT 色度中位:", round(float(np.hypot(rgb_to_lab(gt)[..., 1], rgb_to_lab(gt)[..., 2])[wash].mean()), 1))
    print("  pred 色度中位:", round(float(np.hypot(lab_pred[..., 1], lab_pred[..., 2])[wash].mean()), 1))
    print("  colorize 色度中位:", round(float(np.median(c_abl[wash])), 2))


if __name__ == "__main__":
    main()