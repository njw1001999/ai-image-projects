"""sr_first / lama_last vs full 的配对显著性检验（合成 GT，2 张）。

输出两套：
  1) 图级配对（n=2）：每张图的 ΔE₀₀ 均值之差 → 只能看方向与幅度，说不了显著性。
  2) 块级配对（16×16 块，每张 660/700 块）：对块均值做符号翻转置换检验。
     注意块之间空间相关，p 值偏乐观，只能当"差值是否成片同向"的辅助证据，
     论文里仍以"趋势性"表述为主。

用法（需要 PHOTO_REAL=1 才能命中 eval 的产物缓存）：
    python scripts/diag_significance.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "eval"))

import numpy as np

import run_eval as E
from app.config import Settings, default_params
from app.db import DB
from app.lab import rgb_to_lab
from app.metrics import delta_e_00
from app.stages import make_ctx
from app.storage import ArtifactStore

BLOCK = 16
RNG = np.random.default_rng(0)


def blocks(d: np.ndarray, b: int = BLOCK) -> np.ndarray:
    h, w = d.shape
    h2, w2 = h // b * b, w // b * b
    return d[:h2, :w2].reshape(h2 // b, b, w2 // b, b).mean(axis=(1, 3)).ravel()


def perm_p(diff: np.ndarray, n: int = 20000) -> float:
    obs = abs(float(diff.mean()))
    s = RNG.choice([-1.0, 1.0], size=(n, diff.size))
    perm = np.abs((s * diff[None, :]).mean(axis=1))
    return float((perm >= obs).mean())


def main():
    settings = Settings(data_dir=ROOT / "data"); settings.ensure()
    db = DB(settings.resolved_db_url); store = ArtifactStore(settings.artifact_dir)
    ctx = make_ctx(db, store, default_params(), settings.data_dir)

    per = {"sr_first": [], "lama_last": []}
    blockdiff = {"sr_first": [], "lama_last": []}
    for i in range(2):
        gt = E.procedural_gt(480 + i * 20, 360)
        png = E.degrade(gt, 2)
        lab_gt = rgb_to_lab(gt)
        d = {}
        for v in ("full", "sr_first", "lama_last"):
            _, pred, *_ = E.run_chain(ctx, db, store, png, f"synthetic_{i}_{v}", {}, E.ORDERS[v])
            d[v] = delta_e_00(lab_gt, rgb_to_lab(pred))
        for v in ("sr_first", "lama_last"):
            per[v].append(float(d[v].mean() - d["full"].mean()))
            bd = blocks(d[v]) - blocks(d["full"])
            blockdiff[v].append(bd)
            print(f"synthetic_{i} {v}: ΔE mean {d[v].mean():.3f} vs full {d['full'].mean():.3f} "
                  f"(diff {per[v][-1]:+.3f}); blocks better {float((bd < 0).mean()) * 100:.1f}%  block diff mean {bd.mean():+.3f}")

    print()
    for v in ("sr_first", "lama_last"):
        diff2 = np.array(per[v])
        print(f"{v}: image-level diffs {diff2.tolist()}  mean {diff2.mean():+.3f}  同向={'yes' if (diff2 < 0).all() or (diff2 > 0).all() else 'no'}  (n=2，无功效)")
        allb = np.concatenate(blockdiff[v])
        print(f"  block-level: n={allb.size}  同向占比={float((allb < 0).mean()) * 100:.1f}%  mean {allb.mean():+.3f}  "
              f"sign-flip p={perm_p(allb):.4g}  (>2 的块占比 {float((np.abs(allb) > 2).mean()) * 100:.1f}%)")
        for i, bd in enumerate(blockdiff[v]):
            print(f"    synthetic_{i}: blocks={bd.size}  同向占比={float((bd < 0).mean()) * 100:.1f}%  p={perm_p(bd):.4g}")


if __name__ == "__main__":
    main()