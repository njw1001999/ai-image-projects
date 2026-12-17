"""正样本集裂纹候选探测：打印每张图的候选数量/最高分候选，生成联系表供人工确认。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.cracks import detect_cracks, overlay_candidates  # noqa: E402
from app.lab import imread_rgb  # noqa: E402


def load(path: Path, max_side: int = 1400) -> np.ndarray:
    rgb = imread_rgb(path)
    h, w = rgb.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        rgb = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return rgb


def main() -> None:
    src = ROOT / "data/demo/crack_pos"
    out = ROOT / "eval/results/crack/pos_probe"
    out.mkdir(parents=True, exist_ok=True)
    tiles = []
    for p in sorted(src.glob("*.jpg")):
        rgb = load(p)
        res = detect_cracks(rgb)
        cands = res["candidates"]
        best = max(cands, key=lambda c: c["pass_ratio"]) if cands else None
        print(f"{p.name:<24} {rgb.shape[1]}x{rgb.shape[0]} n={res['n']} "
              f"ratio={float((res['mask'] > 0).mean()) * 100:.2f}% "
              + (f"best pass={best['pass_ratio']:.2f} sym={best['sym']:.2f} span={best['span_ratio']:.2f}"
                 if best else ""))
        vis = overlay_candidates(rgb, cands)
        vis = (np.clip(vis, 0, 1) * 255).astype(np.uint8)[..., ::-1]
        cv2.imwrite(str(out / f"{p.stem}_overlay.png"), vis)
        th = cv2.resize(vis, (360, int(360 * rgb.shape[0] / rgb.shape[1])))
        cv2.putText(th, f"{p.stem} n={res['n']}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(th)

    cols = 4
    cell_h = max(t.shape[0] for t in tiles)
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * cell_h, cols * 360, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[r * cell_h:r * cell_h + t.shape[0], c * 360:c * 360 + t.shape[1]] = t
    cv2.imwrite(str(out / "_sheet.png"), sheet)
    print("sheet:", out / "_sheet.png")


if __name__ == "__main__":
    main()