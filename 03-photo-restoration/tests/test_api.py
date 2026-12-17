from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402


def photo_bytes(w=240, h=180) -> bytes:
    yy, xx = np.mgrid[0:h, 0:w]
    v = 0.6 + 0.2 * np.sin(xx / 30.0) + 0.1 * np.cos(yy / 25.0)
    rgb = np.stack([v * 1.05, v * 0.98, v * 0.8], -1)
    img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return buf.getvalue()


def test_api_end_to_end(tmp_path):
    settings = Settings(data_dir=tmp_path, db_url=f"sqlite:///{tmp_path/'api.db'}")
    app = create_app(settings)
    client = TestClient(app)

    health = client.get("/api/health").json()
    assert health["ok"] and health["adapters"]["colorize"]["mode"] == "stub"

    res = client.post("/api/tasks", files={"file": ("old.png", photo_bytes(), "image/png")})
    assert res.status_code == 200, res.text
    task_id = res.json()["task_id"]

    task = client.get(f"/api/tasks/{task_id}").json()
    assert task["state"] == "done", task
    assert task["progress"] == 1.0

    out = client.get(f"/api/tasks/{task_id}/result.png")
    assert out.status_code == 200 and out.content[:8] == b"\x89PNG\r\n\x1a\n"
    before = out.content

    orig = client.get(f"/api/tasks/{task_id}/original.png")
    assert orig.status_code == 200

    hint = client.post(f"/api/tasks/{task_id}/hints",
                       json={"points": [{"x": 40, "y": 30, "color": "#d08a5a"}]})
    assert hint.status_code == 200, hint.text
    assert "colorize" in hint.json()["enqueued"]

    after = client.get(f"/api/tasks/{task_id}/result.png").content
    assert after != before

    stages = client.get(f"/api/tasks/{task_id}/stages").json()["stages"]
    assert sum(1 for s in stages if s["stage"] == "sr") == 1, "hint 不应触发超分重跑"


def test_confidence_and_colorfix_roundtrip(tmp_path):
    """置信度图要能被前端直接叠图；"自动修复色斑"只能重算轻活，不能重跑上游。"""
    settings = Settings(data_dir=tmp_path, db_url=f"sqlite:///{tmp_path/'api3.db'}")
    client = TestClient(create_app(settings))
    task_id = client.post("/api/tasks", files={"file": ("o.png", photo_bytes(), "image/png")}).json()["task_id"]

    task = client.get(f"/api/tasks/{task_id}").json()
    assert task["confidence"] is not None, "composite 应暴露置信度统计"
    assert "low_ratio" in task["confidence"] and "conf_mean" in task["confidence"]

    conf = client.get(f"/api/tasks/{task_id}/confidence.png")
    assert conf.status_code == 200 and conf.content[:8] == b"\x89PNG\r\n\x1a\n"

    before = client.get(f"/api/tasks/{task_id}/stages").json()["stages"]
    sr_runs = sum(1 for s in before if s["stage"] == "sr")

    r = client.post(f"/api/tasks/{task_id}/colorfix", json={"enabled": True, "strength": 0.9})
    assert r.status_code == 200, r.text

    after = client.get(f"/api/tasks/{task_id}/stages").json()["stages"]
    assert sum(1 for s in after if s["stage"] == "sr") == sr_runs, "色斑抑制不该触发超分重跑"
    assert any(s["stage"] == "post" for s in after)


def test_mask_upload_validates_size(tmp_path):
    settings = Settings(data_dir=tmp_path, db_url=f"sqlite:///{tmp_path/'api2.db'}")
    client = TestClient(create_app(settings))
    task_id = client.post("/api/tasks", files={"file": ("o.png", photo_bytes(), "image/png")}).json()["task_id"]

    bad = io.BytesIO()
    Image.new("L", (10, 10), 255).save(bad, "PNG")
    r = client.post(f"/api/tasks/{task_id}/mask", files={"file": ("m.png", bad.getvalue(), "image/png")})
    assert r.status_code == 400

    meta = client.get(f"/api/tasks/{task_id}").json()
    w, h = Image.open(io.BytesIO(client.get(f"/api/tasks/{task_id}/original.png").content)).size
    good = io.BytesIO()
    m = Image.new("L", (w, h), 0)
    m.paste(255, (10, 10, 40, 40))
    m.save(good, "PNG")
    r2 = client.post(f"/api/tasks/{task_id}/mask", files={"file": ("m.png", good.getvalue(), "image/png")})
    assert r2.status_code == 200, r2.text
    assert "inpaint" in r2.json()["enqueued"]