"""代码哈希版本：改实现必须自动失效，不再靠人记 bump。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tests"))

import pytest  # noqa: E402

from app import orchestrator  # noqa: E402
from app.config import Settings, default_params  # noqa: E402
from app.db import DB  # noqa: E402
from app.orchestrator import advance, create_task, run_task_inline  # noqa: E402
from app.stages import make_ctx  # noqa: E402
from app.storage import ArtifactStore  # noqa: E402
from app.versioning import all_hashes, code_hash  # noqa: E402
from test_pipeline import synthetic_photo  # noqa: E402


def _env(tmp_path):
    settings = Settings(data_dir=tmp_path, db_url=f"sqlite:///{tmp_path/'d.db'}")
    settings.ensure()
    db = DB(settings.resolved_db_url)
    store = ArtifactStore(settings.artifact_dir)
    return make_ctx(db, store, default_params(), settings.data_dir), db, store


def test_no_manual_version_fields_left():
    """手工 v 已经骗过缓存两次，参数表里不该再有它。"""
    params = default_params()
    for stage, values in params.items():
        if isinstance(values, dict):
            assert "v" not in values, f"{stage} 还留着手工版本号"


def test_code_hash_is_stable_and_shaped():
    h = code_hash("post")
    assert len(h) == 8 and all(c in "0123456789abcdef" for c in h)
    assert code_hash("post") == h                      # 同一次运行内稳定
    hashes = all_hashes()
    assert set(hashes) == {"preprocess", "inpaint", "sr", "colorize", "composite", "face", "post"}


def test_stage_hash_is_per_stage_not_global():
    """按阶段最小闭包：sr 与 post 的实现不同，哈希不该相同。"""
    assert code_hash("sr") != code_hash("post")


def test_changing_code_hash_must_miss(tmp_path, monkeypatch):
    """把阶段的代码哈希改掉 = 模拟改了实现，必须重算而不是命中旧产物。"""
    ctx, db, store = _env(tmp_path)
    data = synthetic_photo()

    t1 = create_task(db, store, data, "a.png")
    advance(ctx, t1)
    run_task_inline(ctx, t1)

    t2 = create_task(db, store, data, "a.png")
    assert all(a["action"] == "cache_hit" for a in advance(ctx, t2))

    real = orchestrator.code_hash
    monkeypatch.setattr(orchestrator, "code_hash",
                        lambda stage: "deadbeef" if stage == "post" else real(stage))
    t3 = create_task(db, store, data, "a.png")
    acted = advance(ctx, t3)
    enq = [a["stage"] for a in acted if a["action"] == "enqueued"]
    assert enq == ["post"], acted                       # 只有 post 失效，上游照常命中


def test_hint_change_still_misses(tmp_path):
    """代码哈希不能盖住参数变化：换 hint 仍必须让颜色分支重算。"""
    ctx, db, store = _env(tmp_path)
    data = synthetic_photo()
    t1 = create_task(db, store, data, "a.png")
    advance(ctx, t1)
    run_task_inline(ctx, t1)

    before = db.latest_done(t1, "colorize")["output_key"]
    orchestrator.add_hints(ctx, t1, [{"x": 40.0, "y": 30.0, "color": "#c8a06e"}], replace=True)
    acted = advance(ctx, t1)
    enq = [a for a in acted if a["action"] == "enqueued"]
    assert [a["stage"] for a in enq][:1] == ["colorize"], acted
    assert enq[0]["key"] != before


def test_missing_file_does_not_crash(tmp_path, monkeypatch):
    """文件读不到时哈希里写 <missing>，既不抛异常也不会与正常情况撞车。"""
    from app import versioning
    monkeypatch.setattr(versioning, "_APP_DIR", tmp_path)
    monkeypatch.setattr(versioning, "_cache", {})
    h = versioning.code_hash("sr")
    assert len(h) == 8
    with pytest.raises(Exception):
        (tmp_path / "stages.py").read_bytes()