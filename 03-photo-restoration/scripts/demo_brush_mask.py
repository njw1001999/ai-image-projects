"""用"画笔掩码"补一条自动划痕掩码漏掉的大裂纹，验证 user_mask 链路（等价于前端 /api/tasks/{id}/mask 上传）。

用法：
  python scripts/demo_brush_mask.py <task_id> <canonical before.png> "<x,y;x,y;...>" <outdir> [--width 11]

脚本做的事：按折线画一张 canonical 尺寸的 L 掩码 -> 存成 mask artifact -> 写回 task.params["user_mask"]
-> advance 重跑受影响阶段 -> 导出 after_brush.png / compare_brush.png（并导出红色掩码叠加 _mask_preview.png）。
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.config import SCHEMA_VERSION, Settings, default_params  # noqa: E402
from app.db import DB  # noqa: E402
from app.orchestrator import advance, finalize, run_task_inline  # noqa: E402
from app.stages import make_ctx  # noqa: E402
from app.storage import ArtifactStore  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_demo import side_by_side  # noqa: E402


def main() -> None:
    task_id = sys.argv[1]
    before = Path(sys.argv[2])
    pts = [tuple(int(v) for v in p.split(",")) for p in sys.argv[3].split(";") if p.strip()]
    outdir = Path(sys.argv[4])
    width = 11
    if "--width" in sys.argv:
        width = int(sys.argv[sys.argv.index("--width") + 1])
    outdir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(str(before))
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.polylines(mask, [np.array(pts, np.int32)], False, 255, width, cv2.LINE_AA)
    mask = (mask > 64).astype(np.uint8) * 255
    cv2.imwrite(str(outdir / "brush_mask.png"), mask)

    vis = img.copy()
    vis[mask > 0] = (0.35 * vis[mask > 0] + 0.65 * np.array([0, 0, 255])).astype(np.uint8)
    cv2.imwrite(str(outdir / "_mask_preview.png"), vis)

    settings = Settings(data_dir=ROOT / "data")
    settings.ensure()
    db = DB(settings.resolved_db_url)
    store = ArtifactStore(settings.artifact_dir)
    ctx = make_ctx(db, store, default_params(), settings.data_dir)

    ok, png = cv2.imencode(".png", mask)
    blob = png.tobytes()
    key = f"mask:{SCHEMA_VERSION}:{hashlib.sha256(blob).hexdigest()[:20]}"
    store.put(key, files={"mask.png": blob}, meta={"size": [w, h]})
    task = db.get_task(task_id)
    assert task is not None, task_id
    params = task["params"]
    params["user_mask"] = key
    db.update_task(task_id, params=json.dumps(params, ensure_ascii=False), version=task["version"] + 1)
    print("mask key:", key, "ratio:", float((mask > 0).mean()))

    acted = advance(ctx, task_id)
    print("enqueued:", [a["stage"] for a in acted])
    run_task_inline(ctx, task_id)
    task = finalize(ctx, task_id)
    print("state:", task["state"])
    for r in db.runs(task_id)[-12:]:
        if r["status"] == "done":
            m = store.meta(r["output_key"])
            print(f"  {r['stage']:<10} {r['output_key']} mask_ratio={m.get('mask_ratio')} fallback={m.get('fallback')}")

    post = db.latest_done(task_id, "post")
    shutil.copy(store.path(post["output_key"]) / "image.png", outdir / "after_brush.png")
    side_by_side(outdir / "before.png", outdir / "after_brush.png", outdir / "compare_brush.png")


if __name__ == "__main__":
    main()