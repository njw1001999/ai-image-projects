from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tests"))

from app.adapters import file_sha  # noqa: E402
from app.config import Settings, default_params  # noqa: E402
from app.db import DB  # noqa: E402
from app.orchestrator import advance, create_task, run_task_inline  # noqa: E402
from app.stages import make_ctx  # noqa: E402
from app.storage import ArtifactStore  # noqa: E402
from test_pipeline import synthetic_photo  # noqa: E402


def _env(tmp_path):
    settings = Settings(data_dir=tmp_path, db_url=f"sqlite:///{tmp_path/'c.db'}")
    settings.ensure()
    db = DB(settings.resolved_db_url)
    store = ArtifactStore(settings.artifact_dir)
    return make_ctx(db, store, default_params(), settings.data_dir), db, store


def test_switching_mode_must_miss(tmp_path):
    ctx, db, store = _env(tmp_path)
    data = synthetic_photo()

    t1 = create_task(db, store, data, "a.png")
    advance(ctx, t1)
    run_task_inline(ctx, t1)

    # 同文件同模式：七阶段全部命中
    t2 = create_task(db, store, data, "a.png")
    act = advance(ctx, t2)
    assert act and all(a["action"] == "cache_hit" for a in act), act

    # 切到 real（模式 + 权重哈希都变）：颜色分支必须 miss，且已算出的 inpaint/sr 不受影响
    ad = ctx.adapters["colorize"]
    ad.info.mode = "real"
    ad.info.weights_sha = "0123456789abcdef"
    t3 = create_task(db, store, data, "a.png")
    act = advance(ctx, t3)
    enq = [a["stage"] for a in act if a["action"] == "enqueued"]
    assert "colorize" in enq, act
    assert "inpaint" not in enq and "sr" not in enq, act

    # 只换权重哈希同样要 miss：先把 colorize 还原，隔离出 face 一个变量
    ad.info.mode = "stub"
    ad.info.weights_sha = ""
    t4 = create_task(db, store, data, "a.png")
    act4 = advance(ctx, t4)
    assert all(a["action"] == "cache_hit" for a in act4), act4

    face_key_before = db.latest_done(t1, "face")["output_key"]
    comp_key_before = db.latest_done(t1, "composite")["output_key"]

    ad2 = ctx.adapters["face"]
    ad2.info.mode = "real"
    ad2.info.version = "gfpgan-real"
    ad2.info.weights_sha = "ffffffffffffffff"
    t5 = create_task(db, store, data, "a.png")
    advance(ctx, t5)
    run_task_inline(ctx, t5)
    assert db.latest_done(t5, "composite")["output_key"] == comp_key_before, "不该因换人脸权重重算合成"
    assert db.latest_done(t5, "face")["output_key"] != face_key_before, "换权重后 face 必须重算"


def test_weight_hash_sensitivity(tmp_path):
    p = tmp_path / "w.pth"
    p.write_bytes(b"version-a" * 1000)
    h1 = file_sha(p)
    p.write_bytes(b"version-b" * 1000)
    h2 = file_sha(p)
    assert h1 and h2 and h1 != h2
    assert file_sha(tmp_path / "missing.pth") == ""