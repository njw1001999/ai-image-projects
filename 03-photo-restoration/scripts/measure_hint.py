"""在真实照片上验证点选 hint 的局部性：只该影响落点附近，不该改动整张图。

用法：python scripts/measure_hint.py [图片路径]
输出：after_hint.png / compare3.png，以及半径内外的 ΔE₀₀ 统计。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import Settings, default_params  # noqa: E402
from app.db import DB  # noqa: E402
from app.lab import rgb_to_lab  # noqa: E402
from app.orchestrator import add_hints, advance, create_task, finalize, run_task_inline  # noqa: E402
from app.stages import make_ctx  # noqa: E402
from app.storage import ArtifactStore  # noqa: E402


def de00(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """CIE76 ΔE。合成链路上没有真彩色 GT，用它衡量"改动量"足够，
    和论文里报的 ΔE₀₀ 不是同一个量，别混用。"""
    return np.linalg.norm(rgb_to_lab(a) - rgb_to_lab(b), axis=-1)


def load(path: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def save(img: np.ndarray, path: Path) -> None:
    cv2.imwrite(str(path), cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))


def main() -> None:
    outdir = ROOT / "demo_web"
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/demo/web/vilma.jpg"

    settings = Settings(data_dir=ROOT / "data")
    db = DB(settings.resolved_db_url)
    store = ArtifactStore(settings.artifact_dir)
    ctx = make_ctx(db, store, default_params(), settings.data_dir)

    task_id = create_task(db, store, src.read_bytes(), src.name)
    advance(ctx, task_id)
    run_task_inline(ctx, task_id)
    finalize(ctx, task_id)
    base = load(store.path(db.latest_done(task_id, "post")["output_key"]) / "image.png")
    save(base, outdir / "after.png")
    h, w = base.shape[:2]

    # 点在右侧背景的青斑上给奶油白：验证"用户一眼看出不对就能改"
    pt = {"x": 0.93 * w, "y": 0.60 * h, "color": "#f2ece0"}
    add_hints(ctx, task_id, [pt])
    t0 = time.perf_counter()
    advance(ctx, task_id)
    run_task_inline(ctx, task_id)
    finalize(ctx, task_id)
    dt = time.perf_counter() - t0
    hinted = load(store.path(db.latest_done(task_id, "post")["output_key"]) / "image.png")
    save(hinted, outdir / "after_hint.png")

    d = de00(base, hinted)
    yy, xx = np.mgrid[0:h, 0:w]
    r = 0.08 * max(h, w)
    inside = ((xx - pt["x"]) ** 2 + (yy - pt["y"]) ** 2) < r * r
    print(f"hint 重算耗时 {dt:.2f}s")
    print(f"ΔE 半径内 mean={d[inside].mean():.2f}  半径外 mean={d[~inside].mean():.2f}")
    print(f"半径外 ΔE>2 的像素占比 {100 * float((d[~inside] > 2).mean()):.2f}%")

    band = (slice(int(0.55 * h), int(0.85 * h)), slice(int(0.90 * w), w))
    for tag, im in (("自动", base), ("加hint", hinted)):
        lab = rgb_to_lab(im)[band]
        print(f"  青斑区 {tag}: L={lab[..., 0].mean():.0f} a={lab[..., 1].mean():.1f} "
              f"b={lab[..., 2].mean():.1f} C={np.hypot(lab[..., 1], lab[..., 2]).mean():.1f}")

    panels = [cv2.imread(str(outdir / f"{n}.png")) for n in ("before", "after", "after_hint")]
    hh = min(p.shape[0] for p in panels)
    panels = [cv2.resize(p, (int(p.shape[1] * hh / p.shape[0]), hh), interpolation=cv2.INTER_AREA)
              for p in panels]
    gap = np.full((hh, 12, 3), 255, np.uint8)
    labels = ("ORIGINAL", "AUTO", "+HINT")
    row = np.hstack([panels[0], gap, panels[1], gap, panels[2]])
    row = np.vstack([np.full((46, row.shape[1], 3), 245, np.uint8), row])
    for i, text in enumerate(labels):
        x = i * (panels[0].shape[1] + 12) + 16
        cv2.putText(row, text, (x, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (32, 32, 32), 2, cv2.LINE_AA)
    cv2.imwrite(str(outdir / "compare3.png"), row)
    print("wrote compare3.png")


if __name__ == "__main__":
    main()