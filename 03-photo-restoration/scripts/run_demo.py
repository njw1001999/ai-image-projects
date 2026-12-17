"""跑一次完整 demo：原图 -> 七阶段 -> result，并导出 before/after/对比图。

用法：python scripts/run_demo.py data/demo/old.png demo
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import numpy as np  # noqa: E402

from app.config import Settings, default_params  # noqa: E402
from app.db import DB  # noqa: E402
from app.orchestrator import add_hints, advance, create_task, finalize, run_task_inline  # noqa: E402
from app.stages import make_ctx  # noqa: E402
from app.storage import ArtifactStore  # noqa: E402


def side_by_side(a_path: Path, b_path: Path, out: Path, labels=("ORIGINAL", "RESTORED")) -> None:
    import cv2

    a = cv2.imread(str(a_path))
    b = cv2.imread(str(b_path))
    target = min(a.shape[0], b.shape[0], 1200)
    a = cv2.resize(a, (int(a.shape[1] * target / a.shape[0]), target), interpolation=cv2.INTER_AREA)
    b = cv2.resize(b, (int(b.shape[1] * target / b.shape[0]), target), interpolation=cv2.INTER_AREA)
    gap = 12
    canvas = np.full((target + 44, a.shape[1] + b.shape[1] + gap, 3), 245, np.uint8)
    canvas[44:, :a.shape[1]] = a
    canvas[44:, a.shape[1] + gap:] = b
    for i, text in enumerate(labels):
        x = 16 if i == 0 else a.shape[1] + gap + 16
        cv2.putText(canvas, text, (x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
    cv2.imwrite(str(out), canvas)


def main() -> None:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/demo/old.png")
    outdir = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / "demo")
    outdir.mkdir(parents=True, exist_ok=True)

    settings = Settings(data_dir=ROOT / "data")
    settings.ensure()
    db = DB(settings.resolved_db_url)
    store = ArtifactStore(settings.artifact_dir)
    ctx = make_ctx(db, store, default_params(), settings.data_dir)

    task_id = create_task(db, store, src.read_bytes(), src.name)
    advance(ctx, task_id)
    run_task_inline(ctx, task_id)
    task = finalize(ctx, task_id)
    print("state:", task["state"], "task:", task_id)
    for r in db.runs(task_id):
        if r["status"] == "done":
            print(f"  {r['stage']:<10} {r['input_key']}")

    pre = db.latest_done(task_id, "preprocess")
    post = db.latest_done(task_id, "post")
    shutil.copy(store.path(pre["output_key"]) / "image.png", outdir / "before.png")
    shutil.copy(store.path(post["output_key"]) / "image.png", outdir / "after.png")
    side_by_side(outdir / "before.png", outdir / "after.png", outdir / "compare.png")

    # hint：在人物面部附近点一个偏暖的肤色，验证只重算轻活
    meta = store.meta(pre["output_key"])
    w, h = meta["size"]
    add_hints(ctx, task_id, [{"x": w * 0.5, "y": h * 0.38, "color": "#c98f6b"},
                             {"x": w * 0.15, "y": h * 0.7, "color": "#5f6f4a"}])
    advance(ctx, task_id)
    run_task_inline(ctx, task_id)
    finalize(ctx, task_id)
    post2 = db.latest_done(task_id, "post")
    shutil.copy(store.path(post2["output_key"]) / "image.png", outdir / "after_hint.png")
    side_by_side(outdir / "before.png", outdir / "after_hint.png", outdir / "compare_hint.png")

    times = {}
    for r in db.runs(task_id):
        if r["started_at"] and r["ended_at"]:
            from datetime import datetime

            times.setdefault(r["stage"], []).append(
                (datetime.fromisoformat(r["ended_at"]) - datetime.fromisoformat(r["started_at"])).total_seconds())
    print("stage seconds:", {k: round(sum(v), 3) for k, v in times.items()})


if __name__ == "__main__":
    main()