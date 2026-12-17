"""SR tile 级缓存验证：等价性（bit-exact）+ 命中行为 + 真实模型单块耗时。

用法：PHOTO_REAL=1 python scripts/diag_tilecache.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402

from app.adapters import RealESRGANAdapter  # noqa: E402
from app.storage import StoreTileCache, ArtifactStore  # noqa: E402
from app.lab import gray_srgb_to_l, imread_rgb, l_to_gray_srgb, rgb_to_l  # noqa: E402

REAL = os.environ.get("PHOTO_REAL", "0") == "1"


def stub_check() -> None:
    ad = RealESRGANAdapter({"tile": 128}, ROOT / "weights")
    tmp = Path(tempfile.mkdtemp(prefix="tilecache_"))
    try:
        store = ArtifactStore(tmp)
        rng = np.random.default_rng(0)
        img = rng.random((300, 220, 3)).astype(np.float32) * 0.5 + 0.25
        c1 = StoreTileCache(store)
        out1 = ad.run(img, 2, cache=c1)
        c2 = StoreTileCache(store)
        out2 = ad.run(img, 2, cache=c2)
        assert np.array_equal(out1, out2), "same input must be identical"
        print(f"stub: 1st run misses={c1.misses} hits={c1.hits}; 2nd run misses={c2.misses} hits={c2.hits} (expect 0 / {c1.misses})")
        # 只改一个 tile 内的像素
        img2 = img.copy()
        img2[20:60, 20:60] += 0.1
        c3 = StoreTileCache(store)
        out3 = ad.run(img2, 2, cache=c3)
        print(f"stub: after editing one 128px tile -> hits={c3.hits} misses={c3.misses}")
        ch = np.any(out3 != out1, axis=-1)
        ys, xs = np.nonzero(ch)
        print(f"stub: changed output bbox y[{ys.min()},{ys.max()}] x[{xs.min()},{xs.max()}] (tile 0 spans y[0,{128*2}) x[0,{128*2}))")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def real_check() -> None:
    ad = RealESRGANAdapter({"tile": 128}, ROOT / "weights")
    assert ad._up is not None, ad.info.note
    rgb = imread_rgb(ROOT / "data/demo/web/higginson.jpg")
    L = rgb_to_l(rgb)
    gray = l_to_gray_srgb(L)[90:350, 40:300]   # 260x260 小裁片，2x2 tile
    t0 = time.time()
    ref = ad.run(gray, 2, cache=None)            # RealESRGANer.enhance 原生分块
    t_ref = time.time() - t0
    tmp = Path(tempfile.mkdtemp(prefix="tilecache_"))
    try:
        store = ArtifactStore(tmp)
        c = StoreTileCache(store)
        t0 = time.time()
        out = ad.run(gray, 2, cache=c)
        t_cold = time.time() - t0
        d = np.abs(out - ref)
        print(f"real equiv: shape={out.shape} max|diff|={d.max():.6f} equal={np.array_equal(out, ref)} "
              f"t_enhance={t_ref:.2f}s t_cached_cold={t_cold:.2f}s misses={c.misses}")
        c2 = StoreTileCache(store)
        t0 = time.time()
        out2 = ad.run(gray, 2, cache=c2)
        t_warm = time.time() - t0
        print(f"real warm: hits={c2.hits} misses={c2.misses} equal={np.array_equal(out2, ref)} t={t_warm:.3f}s")
        # 局部改动：只改右下 40x40 区域（落在 tile (1,1) 内）
        gray2 = gray.copy()
        gray2[190:230, 190:230] = 0.7
        c3 = StoreTileCache(store)
        t0 = time.time()
        out3 = ad.run(gray2, 2, cache=c3)
        t_inc = time.time() - t0
        print(f"real local edit: hits={c3.hits} misses={c3.misses} t={t_inc:.2f}s")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # 全图 + tile=256 的单块耗时画像
    full = l_to_gray_srgb(rgb_to_l(imread_rgb(ROOT / "data/demo/web/higginson.jpg")))
    for ts in (256, 512):
        ad2 = RealESRGANAdapter({"tile": ts}, ROOT / "weights")
        tmp = Path(tempfile.mkdtemp(prefix="tilecache_"))
        try:
            store = ArtifactStore(tmp)
            c = StoreTileCache(store)
            t0 = time.time()
            ad2.run(full, 2, cache=c)
            print(f"real full {full.shape[1]}x{full.shape[0]} tile={ts}: misses={c.misses} total={time.time()-t0:.1f}s "
                  f"({(time.time()-t0)/max(c.misses,1):.1f}s/tile)")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    stub_check()
    if REAL:
        real_check()