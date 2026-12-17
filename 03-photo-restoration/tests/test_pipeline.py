from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import Settings, default_params  # noqa: E402
from app.db import DB  # noqa: E402
from app.lab import lab_to_rgb, l_to_gray_srgb, rgb_to_l, rgb_to_lab  # noqa: E402
from app.stages import _wb_preserve_l  # noqa: E402
from app.orchestrator import add_hints, advance, create_task, finalize, run_task_inline  # noqa: E402
from app.stages import make_ctx  # noqa: E402
from app.storage import ArtifactStore  # noqa: E402


def synthetic_photo(w=320, h=240) -> bytes:
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:h, 0:w]
    base = 0.55 + 0.25 * np.sin(xx / 40.0) * np.cos(yy / 60.0)
    rgb = np.stack([base * 1.02, base * 0.96, base * 0.82], -1)
    rgb += rng.normal(0, 0.01, rgb.shape)
    rgb[60:64, 40:260] = 0.08          # 划痕
    img = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture()
def env(tmp_path):
    settings = Settings(data_dir=tmp_path, db_url=f"sqlite:///{tmp_path/'t.db'}")
    settings.ensure()
    db = DB(settings.resolved_db_url)
    store = ArtifactStore(settings.artifact_dir)
    ctx = make_ctx(db, store, default_params(), settings.data_dir)
    return settings, db, store, ctx


def test_lab_roundtrip():
    rng = np.random.default_rng(0)
    rgb = rng.random((32, 32, 3), dtype=np.float32)
    back = lab_to_rgb(rgb_to_lab(rgb))
    assert np.abs(back - rgb).max() < 1e-4


def test_neutral_gray_ab_zero():
    """ab 零点（uint8 口径 128）必须严格中性：l_to_gray_srgb 三通道相等，
    回 LAB 后 a/b ≈ 0，往返不出现偏粉/偏蓝。"""
    L = np.array([[10.0, 35.0, 60.0, 85.0]], np.float32)
    gray = l_to_gray_srgb(L)
    assert np.abs(gray[..., 0] - gray[..., 1]).max() < 1e-5
    assert np.abs(gray[..., 1] - gray[..., 2]).max() < 1e-5
    lab = rgb_to_lab(gray)
    assert np.abs(lab[..., 1]).max() < 1e-3
    assert np.abs(lab[..., 2]).max() < 1e-3
    back = lab_to_rgb(lab)
    assert np.abs(back - gray).max() < 1e-4


def test_wb_only_acts_on_ab():
    """灰世界只中和 ab，L* 必须逐像素保持原始值；强度 0 时 ab 不变。"""
    rng = np.random.default_rng(7)
    rgb = np.clip(rng.random((24, 24, 3), dtype=np.float32) * 0.7 + 0.2, 0, 1)
    L0 = rgb_to_l(rgb)
    out, meta = _wb_preserve_l(rgb, strength=1.0)
    assert np.abs(rgb_to_l(out) - L0).max() < 1e-3
    lab0, lab1 = rgb_to_lab(rgb), rgb_to_lab(out)
    assert np.abs(lab1[..., 0] - lab0[..., 0]).max() < 1e-3
    out0, _ = _wb_preserve_l(rgb, strength=0.0)
    assert np.abs(out0 - rgb).max() < 1e-4


def test_full_pipeline_and_cache(env):
    _, db, store, ctx = env
    data = synthetic_photo()
    task_id = create_task(db, store, data, "demo.png")
    advance(ctx, task_id)
    task = run_task_inline(ctx, task_id)
    finalize(ctx, task_id)
    task = db.get_task(task_id)
    assert task["state"] == "done", task
    assert store.exists(task["result_key"])
    runs = [r for r in db.runs(task_id) if r["status"] == "done"]
    assert {r["stage"] for r in runs} == {"preprocess", "inpaint", "sr", "colorize", "composite", "face", "post"}

    # 同一个文件再次上传：七阶段全部内容寻址命中，不产生新的计算
    task2 = create_task(db, store, data, "demo.png")
    act = advance(ctx, task2)
    assert all(a["action"] == "cache_hit" for a in act), act
    assert task2 != task_id
    assert len({r["stage"] for r in db.runs(task2)}) == 7


def test_hint_only_recomputes_light_stages(env):
    _, db, store, ctx = env
    task_id = create_task(db, store, synthetic_photo(), "demo.png")
    advance(ctx, task_id)
    run_task_inline(ctx, task_id)
    finalize(ctx, task_id)

    sr_before = db.latest_done(task_id, "sr")["output_key"]
    color_before = db.latest_done(task_id, "colorize")["output_key"]
    result_before = store.read_bytes(db.get_task(task_id)["result_key"], "image.png")
    counts = lambda: {s: len([r for r in db.runs(task_id) if r["stage"] == s])
                      for s in ("preprocess", "inpaint", "sr", "colorize", "composite", "face", "post")}
    before = counts()

    add_hints(ctx, task_id, [{"x": 80.0, "y": 60.0, "color": "#c8875a"}])
    advance(ctx, task_id)
    run_task_inline(ctx, task_id)
    finalize(ctx, task_id)
    after = counts()

    assert after["sr"] == before["sr"], "超分不该重跑"          # 复用缓存的 L_h
    assert after["inpaint"] == before["inpaint"], "修复不该重跑"
    for s in ("colorize", "composite", "face", "post"):
        assert after[s] == before[s] + 1, (s, before, after)
    assert db.latest_done(task_id, "sr")["output_key"] == sr_before
    assert db.latest_done(task_id, "colorize")["output_key"] != color_before
    result_after = store.read_bytes(db.get_task(task_id)["result_key"], "image.png")
    assert result_after != result_before


def test_geometry_roundtrip():
    from app.geometry import Frame

    f = Frame(w=800, h=600, scale=2.0, ox=4.0, oy=-2.0)
    pts = np.array([[10.0, 20.0], [300.0, 100.0]], np.float32)
    back = f.unmap_points(f.map_points(pts))
    assert np.allclose(back, pts, atol=1e-4)