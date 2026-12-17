"""真实模式端到端验证：新预处理（裂纹候选 + 可选裁边）→ 接口确认裂纹 → SR tile 缓存复用。

走真实 HTTP 接口（TestClient）：POST /api/tasks → GET cracks → POST cracks/confirm
→ POST /preprocess{trim_border}，记录每步耗时、sr_tiles 命中统计，并导出各步结果图。

用法：PHOTO_REAL=1 python scripts/demo_e2e_cracks.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402

REAL = os.environ.get("PHOTO_REAL", "0") == "1"
OUT = ROOT / "demo_higginson"


def last_ms(task: dict, stage: str) -> float:
    arr = task.get("timings_ms", {}).get(stage) or []
    return round(arr[-1]) if arr else -1


def brief(t: dict) -> str:
    st = ["preprocess", "inpaint", "sr", "colorize", "composite", "face", "post"]
    return " ".join(f"{s}={last_ms(t, s)}ms" for s in st if last_ms(t, s) >= 0)


def main() -> None:
    tag = "real" if REAL else "stub"
    settings = Settings(data_dir=ROOT / "data")
    client = TestClient(create_app(settings))
    src = ROOT / "data/demo/web/higginson.jpg"

    # ---- 1. 自动流程（默认参数：trim_border=False，crack_auto=False）----
    t0 = time.time()
    r = client.post("/api/tasks", files={"file": ("higginson.jpg", src.read_bytes(), "image/jpeg")})
    wall1 = time.time() - t0
    tid = r.json()["task_id"]
    t1 = client.get(f"/api/tasks/{tid}").json()
    print(f"[{tag}] task {tid} state={t1['state']} v{t1['version']} wall={wall1:.1f}s")
    print("  stages:", brief(t1))
    print("  cracks n=%d" % t1["cracks"]["n"], [(c["id"], c["points"], c["span_ratio"], c["pass_ratio"], c["sym"])
                                                for c in t1["cracks"]["candidates"]])
    print("  sr_tiles:", t1["sr_tiles"])
    print("  trim:", t1.get("trim"))
    (OUT / "e2e_1_auto.png").write_bytes(client.get(f"/api/tasks/{tid}/result.png").content)
    (OUT / "e2e_1_cracks_overlay.png").write_bytes(client.get(f"/api/tasks/{tid}/cracks.png").content)

    # ---- 2. 用户点「确认修复裂纹」：全部候选并入 user_mask，重跑 ----
    assert t1["cracks"]["n"] >= 1, "higginson 应检出斜裂纹候选"
    t0 = time.time()
    r = client.post(f"/api/tasks/{tid}/cracks/confirm", json={"ids": None})
    wall2 = time.time() - t0
    body = r.json()
    print(f"[{tag}] confirm -> version={body['version']} confirmed={body['confirmed']} enqueued={body['enqueued']} wall={wall2:.1f}s")
    t2 = client.get(f"/api/tasks/{tid}").json()
    print(f"  state={t2['state']} v{t2['version']}")
    print("  stages:", brief(t2))
    print("  sr_tiles:", t2["sr_tiles"])
    (OUT / "e2e_2_cracks.png").write_bytes(client.get(f"/api/tasks/{tid}/result.png").content)

    # ---- 3. 打开「自动裁边」：预处理重新裁边 → 全流程重算（L 变了，tile 全 miss）----
    t0 = time.time()
    r = client.post(f"/api/tasks/{tid}/preprocess", json={"trim_border": True})
    wall3 = time.time() - t0
    body = r.json()
    print(f"[{tag}] trim on -> version={body.get('version')} changed={body.get('changed')} wall={wall3:.1f}s")
    t3 = client.get(f"/api/tasks/{tid}").json()
    print(f"  state={t3['state']} v{t3['version']}")
    print("  trim:", t3.get("trim"))
    print("  cracks n=%d" % t3["cracks"]["n"], [(c["id"], c["points"], c["span_ratio"], c["pass_ratio"], c["sym"])
                                                for c in t3["cracks"]["candidates"]])
    print("  stages:", brief(t3))
    print("  sr_tiles:", t3["sr_tiles"])
    (OUT / "e2e_3_trim.png").write_bytes(client.get(f"/api/tasks/{tid}/result.png").content)
    (OUT / "e2e_3_canon.png").write_bytes(client.get(f"/api/tasks/{tid}/original.png").content)
    (OUT / "e2e_3_cracks_overlay.png").write_bytes(client.get(f"/api/tasks/{tid}/cracks.png").content)
    print("task_id:", tid)


if __name__ == "__main__":
    main()