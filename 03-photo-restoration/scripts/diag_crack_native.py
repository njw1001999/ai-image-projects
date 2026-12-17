"""原生分辨率核对：负样本 11 张 + 旧正样本 6 张，在默认阈值与 pass_min=0.50 下各跑一次。"""
from __future__ import annotations
import sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.cracks import detect_cracks  # noqa: E402
from app.lab import imread_rgb  # noqa: E402

NEG = ([ROOT / "data/demo/web/vilma.jpg", ROOT / "data/demo/web/hessling.jpg",
        ROOT / "data/demo/web/t1.jpg"]
       + sorted((ROOT / "data/demo/ref_color").glob("c[0-9].jpg"))
       + [ROOT / "data/demo/old.png", ROOT / "data/demo/old_1024.png"])
OLD = [ROOT / "demo_higginson/before.png"] + sorted((ROOT / "data/demo/crack").glob("crack_*.jpg"))

out = []
for label, files in (("NEG", NEG), ("OLD", OLD)):
    for p in files:
        rgb = imread_rgb(p)
        t = time.time()
        a = detect_cracks(rgb)
        b = detect_cracks(rgb, min_pass=0.50)
        ra = float((a["mask"] > 0).mean()) * 100
        rb = float((b["mask"] > 0).mean()) * 100
        line = (f"{label} {p.stem:<18} {rgb.shape[1]}x{rgb.shape[0]} "
                f"default n={a['n']} ({ra:.2f}%) | pass0.50 n={b['n']} ({rb:.2f}%) ({time.time()-t:.1f}s)")
        print(line)
        out.append(line)
(ROOT / "eval/results/crack/thresholds/native_check.txt").write_text("\n".join(out) + "\n", encoding="utf-8")