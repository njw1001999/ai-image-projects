"""语义层 recall 的旋钮扫描：在合成 GT 上把 tol / 网格 / min_chroma 扫一遍，看 precision-recall 怎么换。

不重跑模型：直接复用 eval 里 full 变体的产物（命中缓存）。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "eval"))

import cv2
import numpy as np

import run_eval as E
from app.config import Settings, default_params
from app.db import DB
from app.lab import rgb_to_lab
from app.metrics import delta_e_00
from app.semantic import check_patches
from app.stages import make_ctx
from app.storage import ArtifactStore


def pr(lab_gt, lab_pred, wrong, grid, tol, min_chroma=12.0):
    rep = check_patches(lab_pred, grid=grid, tol=tol, min_chroma=min_chroma, max_flags=100000)
    hit = {(f["x"], f["y"]) for f in rep["flagged"]}
    near = {(f["x"], f["y"]) for f in rep["near_miss"]}
    tp = len(hit & wrong)
    return (round(tp / max(len(hit), 1), 3), round(tp / max(len(wrong), 1), 3),
            round(len((hit | near) & wrong) / max(len(hit | near), 1), 3),
            round(len((hit | near) & wrong) / max(len(wrong), 1), 3), len(hit))


def main():
    settings = Settings(data_dir=ROOT / "data"); settings.ensure()
    db = DB(settings.resolved_db_url); store = ArtifactStore(settings.artifact_dir)
    ctx = make_ctx(db, store, default_params(), settings.data_dir)

    for i in range(2):
        gt = E.procedural_gt(480 + i * 20, 360)
        png = E.degrade(gt, 2)
        _, pred, *_ = E.run_chain(ctx, db, store, png, f"synthetic_{i}_full", {}, E.ORDERS["full"])
        if pred.shape[:2] != gt.shape[:2]:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
        lab_gt, lab_pred = rgb_to_lab(gt), rgb_to_lab(pred)
        step = 16
        h, w = pred.shape[:2]
        wrong = set()
        for y in range(0, h, step):
            for x in range(0, w, step):
                if float(delta_e_00(lab_gt[y:y + step, x:x + step], lab_pred[y:y + step, x:x + step]).mean()) > 6.0:
                    wrong.add((x, y))
        print(f"\n=== synthetic_{i}  wrong={len(wrong)} ===")
        print(f"{'grid':>5}{'tol':>5}{'minc':>6} {'P':>6}{'R':>6}{'P+near':>8}{'R+near':>7}{'flagged':>8}")
        for grid in (16, 24):
            for tol in (6.0, 4.0, 2.0):
                for minc in (12.0, 8.0):
                    p, r, pn, rn, nf = pr(lab_gt, lab_pred, wrong, grid, tol, minc)
                    print(f"{grid:>5}{tol:>5}{minc:>6} {p:>6}{r:>6}{pn:>8}{rn:>7}{nf:>8}")


if __name__ == "__main__":
    main()