"""裂纹候选几何分支的误检率 / 召回测量。

正样本（带裂纹底片）：demo_higginson/before.png + data/demo/crack/*.jpg
负样本（无裂纹）：data/demo/web/{vilma,hessling,t1}.jpg + data/demo/ref_color/c1..c6.jpg
误检率定义 = 负样本上被标为裂纹候选的像素占比（max / mean）。
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.cracks import detect_cracks  # noqa: E402
from app.lab import imread_rgb  # noqa: E402

POS = [ROOT / "demo_higginson/before.png"] + sorted((ROOT / "data/demo/crack").glob("crack_*.jpg"))
NEG = ([ROOT / "data/demo/web/vilma.jpg", ROOT / "data/demo/web/hessling.jpg", ROOT / "data/demo/web/t1.jpg"]
       + sorted((ROOT / "data/demo/ref_color").glob("c[0-9].jpg"))
       + [p for p in (ROOT / "data/demo/old.png", ROOT / "data/demo/old_1024.png") if p.exists()])


def run(path: Path, save_dir: Path | None = None) -> tuple[int, float, list[dict]]:
    rgb = imread_rgb(path)
    out = detect_cracks(rgb)
    ratio = float((out["mask"] > 0).mean())
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        vis = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)[..., ::-1].copy()
        for c in out["candidates"]:
            pts = np.array(c["points"], np.int32)
            cv2.line(vis, tuple(pts[0]), tuple(pts[1]), (0, 0, 255), 3)
            mid = (pts[0] + pts[1]) // 2
            cv2.putText(vis, f'#{c["id"]} p={c["pass_ratio"]:.2f}', (int(mid[0]), int(mid[1]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(save_dir / f"{path.stem}_cracks.png"), vis)
    return out["n"], ratio, out["candidates"]


def main() -> None:
    outdir = ROOT / "eval/results/crack"
    print("== 正样本（带裂纹）==")
    pos_rows = []
    for p in POS:
        n, ratio, cs = run(p, outdir)
        pos_rows.append((p.name, n, ratio))
        print(f"{p.name:<22} n={n} mask_ratio={ratio*100:.2f}%")
        for c in cs:
            print(f"    #{c['id']} span={c['span']:.0f}px ({c['span_ratio']*100:.0f}%短边) "
                  f"rms={c['straight_rms']:.2f} pass={c['pass_ratio']:.2f} run={c['run_ratio']:.2f} "
                  f"sym={c['sym']:.2f} con={c['contrast']} sat={c['sat']} pts={c['points']}")
    print("\n== 负样本（无裂纹）==")
    neg_ratios = []
    for p in NEG:
        n, ratio, cs = run(p, outdir)
        neg_ratios.append(ratio)
        flag = "  <-- FP" if n else ""
        print(f"{p.name:<22} n={n} mask_ratio={ratio*100:.2f}%{flag}")
        for c in cs:
            print(f"    #{c['id']} span={c['span']:.0f}px ({c['span_ratio']*100:.0f}%短边) "
                  f"rms={c['straight_rms']:.2f} pass={c['pass_ratio']:.2f} run={c['run_ratio']:.2f} "
                  f"sym={c['sym']:.2f} con={c['contrast']} sat={c['sat']} pts={c['points']}")
    print("\nFP rate (负样本被标像素占比): max=%.3f%%  mean=%.3f%%  (阈值 0.5%%)"
          % (max(neg_ratios) * 100, float(np.mean(neg_ratios)) * 100))
    print("over_0.5pct:", max(neg_ratios) > 0.005)


if __name__ == "__main__":
    main()