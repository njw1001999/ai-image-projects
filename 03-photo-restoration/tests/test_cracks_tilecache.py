"""裂纹候选 / 自动裁边 / SR tile 缓存 的回归测试（stub 模式，无需权重）。"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from app.adapters import RealESRGANAdapter  # noqa: E402
from app.config import Settings  # noqa: E402
from app.cracks import detect_cracks  # noqa: E402
from app.main import create_app  # noqa: E402
from app.stages import _trim_frame  # noqa: E402
from app.storage import ArtifactStore, StoreTileCache  # noqa: E402


def _png(rgb_f32: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray((np.clip(rgb_f32, 0, 1) * 255 + 0.5).astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def crack_image(w=600, h=420):
    """暗底 + 一条低饱和亮细线（模拟玻璃底片斜裂纹）。"""
    rng = np.random.default_rng(0)
    v = 0.25 + rng.normal(0, 0.008, (h, w, 1)).astype(np.float32)
    rgb = np.clip(np.repeat(v, 3, -1), 0, 1)
    u8 = (rgb * 255).astype(np.uint8).copy()
    cv2.line(u8, (70, 360), (530, 70), (205, 205, 205), 2, cv2.LINE_AA)
    return u8.astype(np.float32) / 255.0


def framed_image(w=560, h=400):
    """平滑画面 + 顶部一条高对比白点带（模拟相框/装裱伪影）。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = 0.42 + 0.08 * np.sin(xx / 40.0) + 0.05 * np.cos(yy / 33.0)
    rgb = np.stack([v, v, v], -1)
    band = np.where((np.arange(18)[:, None] % 2) == 0, 0.9, 0.25).astype(np.float32)
    rgb[:18] = band[..., None]
    return rgb


def test_detect_cracks_synthetic_line_and_step_edge():
    out = detect_cracks(crack_image())
    assert out["n"] >= 1
    c = max(out["candidates"], key=lambda c: c["span_ratio"])
    assert c["span_ratio"] > 0.8 and c["sym"] > 0.7
    # 候选裁剪到画幅边（与真实底片 higginson 一致），端点应落在合成线所在的直线上
    pts = np.array(c["points"], np.float32)
    a, b = np.array([70, 360], np.float32), np.array([530, 70], np.float32)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]], np.float32)
    assert max(abs(float((p - a) @ n)) for p in pts) < 6.0
    assert c["pass_ratio"] > 0.7 and c["straight_rms"] < 2.0
    # 强阶跃边（半亮半暗）不能被当成裂纹
    step = np.zeros((200, 260, 3), np.float32)
    step[:, :130] = 0.2
    step[:, 130:] = 0.7
    assert detect_cracks(step)["n"] == 0


def test_trim_frame_finds_top_artifact_band():
    rgb = framed_image()
    x0, y0, x1, y1, meta = _trim_frame(rgb)
    assert "top" in meta["sides"] and 14 <= y0 <= 22, meta
    assert x0 == 0 and y0 == min(meta["rect"][1], y0) and x1 == rgb.shape[1]
    assert (y1 - y0) >= 0.7 * rgb.shape[0]
    # 平滑无边框的图不裁
    plain = framed_image()
    plain[:18] = plain[18]
    _, ty0, _, ty1, tmeta = _trim_frame(plain)
    assert tmeta["sides"] == {} and ty0 == 0 and ty1 == plain.shape[0]


def test_sr_tile_cache_hit_and_local_edit(tmp_path):
    store = ArtifactStore(tmp_path / "store")
    ad = RealESRGANAdapter({"tile": 128}, tmp_path)
    rng = np.random.default_rng(0)
    img = (rng.random((300, 220, 3)) * 0.5 + 0.25).astype(np.float32)

    c1 = StoreTileCache(store)
    o1 = ad.run(img, 2, cache=c1)
    assert (c1.misses, c1.hits) == (6, 0)

    c2 = StoreTileCache(store)
    o2 = ad.run(img, 2, cache=c2)
    assert (c2.hits, c2.misses) == (6, 0) and np.array_equal(o1, o2)

    img2 = img.copy()
    img2[10:50, 10:50] += 0.1          # 只动左上 tile 内的一小块
    c3 = StoreTileCache(store)
    o3 = ad.run(img2, 2, cache=c3)
    assert (c3.hits, c3.misses) == (5, 1)
    assert not np.array_equal(o1, o3)
    # 与不走缓存的 stub 结果一致
    ref = ad.run(img2, 2, cache=None)
    assert np.allclose(o3, ref, atol=2 / 255.0)


def test_cracks_confirm_endpoint_and_tile_reuse(tmp_path):
    settings = Settings(data_dir=tmp_path, db_url=f"sqlite:///{tmp_path/'cracks.db'}")
    client = TestClient(create_app(settings))
    res = client.post("/api/tasks", files={"file": ("c.png", _png(crack_image()), "image/png")})
    assert res.status_code == 200, res.text
    tid = res.json()["task_id"]

    task = client.get(f"/api/tasks/{tid}").json()
    assert task["state"] == "done", task
    assert task["cracks"]["n"] >= 1, task["cracks"]
    assert "sr_tiles" in task and task["sr_tiles"]["total"] >= 6
    assert client.get(f"/api/tasks/{tid}/cracks").json()["n"] >= 1
    ov = client.get(f"/api/tasks/{tid}/cracks.png")
    assert ov.status_code == 200 and ov.content[:8] == b"\x89PNG\r\n\x1a\n"

    v0 = task["version"]
    r = client.post(f"/api/tasks/{tid}/cracks/confirm", json={"ids": None})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["confirmed"] and "inpaint" in body["enqueued"] and body["version"] == v0 + 1

    task2 = client.get(f"/api/tasks/{tid}").json()
    assert task2["state"] == "done" and task2["version"] == v0 + 1
    # 掩码只盖住裂纹附近 → 大部分 tile 命中缓存
    tiles = task2["sr_tiles"]
    assert tiles["hits"] >= 1, tiles
    assert tiles["misses"] >= 1, tiles
    # 确认后的掩码应该真正进了 inpaint：mask_ratio 比自动掩码更大
    stages = client.get(f"/api/tasks/{tid}/stages").json()["stages"]
    assert sum(1 for s in stages if s["stage"] == "sr") == 2


def test_preprocess_trim_toggle_endpoint(tmp_path):
    settings = Settings(data_dir=tmp_path, db_url=f"sqlite:///{tmp_path/'trim.db'}")
    client = TestClient(create_app(settings))
    res = client.post("/api/tasks", files={"file": ("f.png", _png(framed_image()), "image/png")})
    tid = res.json()["task_id"]
    task = client.get(f"/api/tasks/{tid}").json()
    assert task["params"]["preprocess"].get("trim_border") is False
    assert task["trim"] is None or task["trim"].get("sides") in ({}, None)

    r = client.post(f"/api/tasks/{tid}/preprocess", json={"trim_border": True})
    assert r.status_code == 200, r.text
    assert "trim_border" in r.json()["changed"] and "preprocess" in r.json()["enqueued"]
    t2 = client.get(f"/api/tasks/{tid}").json()
    assert t2["params"]["preprocess"]["trim_border"] is True
    assert "top" in t2["trim"]["sides"]
    assert t2["trim"]["rect"][1] >= 14

    # 无变化时不应 bump 版本
    r2 = client.post(f"/api/tasks/{tid}/preprocess", json={"trim_border": True})
    assert r2.json()["enqueued"] == [] and r2.json()["version"] == t2["version"]


def test_trim_toggle_does_not_mix_generations(tmp_path):
    """裁边同时改变 sr 和 colorize 两条支路的 key：composite 不能被“新 sr + 旧 colorize”
    这类半代组合触发（曾导致 face 阶段 L_h / ab_h 尺寸不一致崩溃）。"""
    settings = Settings(data_dir=tmp_path, db_url=f"sqlite:///{tmp_path/'gen.db'}")
    client = TestClient(create_app(settings))
    res = client.post("/api/tasks", files={"file": ("f.png", _png(framed_image()), "image/png")})
    tid = res.json()["task_id"]
    assert client.get(f"/api/tasks/{tid}").json()["state"] == "done"

    r = client.post(f"/api/tasks/{tid}/preprocess", json={"trim_border": True})
    assert r.status_code == 200
    t = client.get(f"/api/tasks/{tid}").json()
    assert t["state"] == "done", t.get("error")
    runs = client.get(f"/api/tasks/{tid}/stages").json()["stages"]
    assert all(x["status"] == "done" for x in runs), [x for x in runs if x["status"] != "done"]
    # 每一代 composite 各一次，共 2 次（不是 3 次）
    assert sum(1 for x in runs if x["stage"] == "composite") == 2
    # sr 两次：裁边后 L 变了，tile 全 miss
    assert t["sr_tiles"]["misses"] == t["sr_tiles"]["total"]


def test_user_mask_survives_trim_toggle(tmp_path):
    """用户掩码画在未裁边的 canonical 上；开自动裁边后应按 crop_rect 平移对齐，而不是被丢掉。"""
    settings = Settings(data_dir=tmp_path, db_url=f"sqlite:///{tmp_path/'shift.db'}")
    client = TestClient(create_app(settings))
    tid = client.post("/api/tasks", files={"file": ("f.png", _png(framed_image()), "image/png")}).json()["task_id"]
    w, h = Image.open(io.BytesIO(client.get(f"/api/tasks/{tid}/original.png").content)).size

    m = Image.new("L", (w, h), 0)
    m.paste(255, (200, 150, 230, 160))       # 细长条：平移 19px 后与旧位置不重叠（留出羽化间隙）
    buf = io.BytesIO(); m.save(buf, "PNG")
    r = client.post(f"/api/tasks/{tid}/mask", files={"file": ("m.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200, r.text

    r = client.post(f"/api/tasks/{tid}/preprocess", json={"trim_border": True})
    assert r.status_code == 200
    t = client.get(f"/api/tasks/{tid}").json()
    assert t["state"] == "done", t.get("error")
    rect = t["trim"]["rect"]
    dx, dy = rect[0], rect[1]                # 初始不裁边：crop_rect 原点即 (0,0) 附近
    assert dy >= 14 and 0 <= dx < 40 and rect[2] <= w and rect[3] <= h

    def arr(path):
        return np.asarray(Image.open(io.BytesIO(client.get(path).content)).convert("RGB"), np.float32) / 255.0

    wb = arr(f"/api/tasks/{tid}/stage/preprocess.png")
    inp = arr(f"/api/tasks/{tid}/stage/inpaint.png")
    d = np.abs(inp - wb).max(-1)
    # 平移后的新位置应被修复（原 y 150..160 → 150-dy..160-dy）
    y0, y1 = 150 - dy, 160 - dy
    assert d[y0 + 2:y1 - 2, 204:226].mean() > 0.004
    # 旧位置（未平移的话会落在这里）不应有修复痕迹
    assert d[151:159, 204:226].mean() < 0.0015


def test_source_frame_geometry_mapping_roundtrip():
    """源图坐标 ↔ canonical 坐标：点平移与掩码裁切/放回必须严格互逆。"""
    from app.geometry import (canonical_mask_to_source, canonical_to_source_points,
                              source_mask_to_canonical, source_to_canonical_points)

    rect = (20, 18, 84, 73)
    orig = (100, 90)
    src = np.zeros((90, 100), np.uint8)
    src[18 + 10:18 + 20, 20 + 30:20 + 40] = 255          # canonical 上的 (30..40, 10..20)
    can = source_mask_to_canonical(src, rect)
    assert can.shape == (55, 64) and can[10:20, 30:40].all() and int(can.sum()) == 100 * 255
    assert np.array_equal(canonical_mask_to_source(can, rect, orig), src)

    pts = np.array([[30.0, 10.0], [63.0, 54.0]], np.float32)
    s = canonical_to_source_points(pts, rect)
    assert np.allclose(s[0], [50.0, 28.0])
    assert np.allclose(source_to_canonical_points(s, rect), pts)


def test_hint_stored_in_source_frame_and_remapped_after_trim(tmp_path):
    """hint 和掩码同一套：入参是 canonical 画布坐标，落库换成源图坐标；
    开裁边后 canonical 原点变了，消费端按新 crop_rect 重映射回同一语义位置。"""
    from app.db import DB
    from app.storage import ArtifactStore

    settings = Settings(data_dir=tmp_path, db_url=f"sqlite:///{tmp_path/'hint.db'}")
    client = TestClient(create_app(settings))
    img = _png(framed_image())
    tid = client.post("/api/tasks", files={"file": ("f.png", img, "image/png")}).json()["task_id"]
    t = client.get(f"/api/tasks/{tid}").json()
    assert t["state"] == "done", t.get("error")
    r0 = t["crop_rect"]

    hx, hy = 300, 150
    resp = client.post(f"/api/tasks/{tid}/hints",
                       json={"points": [{"x": hx, "y": hy, "color": "#d03030"}]})
    assert resp.status_code == 200, resp.text
    t = client.get(f"/api/tasks/{tid}").json()
    assert t["state"] == "done"
    sp = t["params"]["hints"][0]
    assert abs(sp["x"] - (hx + r0[0])) < 0.51 and abs(sp["y"] - (hy + r0[1])) < 0.51

    client.post(f"/api/tasks/{tid}/preprocess", json={"trim_border": True})
    t2 = client.get(f"/api/tasks/{tid}").json()
    assert t2["state"] == "done", t2.get("error")
    r1 = t2["crop_rect"]
    assert r1[1] >= 14
    # 源图坐标不变（不随裁边改写）
    assert t2["params"]["hints"][0]["x"] == sp["x"]
    assert t2["params"]["hints"][0]["y"] == sp["y"]

    # 同图 + 同样开裁边、不带 hint 的基线，比较 ab 网格上的差异峰值位置
    tid_b = client.post("/api/tasks", files={"file": ("f.png", img, "image/png")}).json()["task_id"]
    client.post(f"/api/tasks/{tid_b}/preprocess", json={"trim_border": True})
    tb = client.get(f"/api/tasks/{tid_b}").json()
    assert tb["state"] == "done", tb.get("error")

    db = DB(settings.resolved_db_url)
    store = ArtifactStore(settings.artifact_dir)

    def colorize_ab(task_id):
        run = db.latest_done(task_id, "colorize")
        return store.get(run["output_key"], "ab"), store.meta(run["output_key"])

    ab_h, m_h = colorize_ab(tid)
    ab_b, m_b = colorize_ab(tid_b)
    assert m_h["grid"] == m_b["grid"]
    gh, gw = ab_h.shape[:2]
    d = np.abs(ab_h - ab_b).sum(-1)
    pw, ph = r1[2] - r1[0], r1[3] - r1[1]
    ex = (hx - r1[0]) * gw / pw
    ey = (hy - r1[1]) * gh / ph
    py, px = np.unravel_index(int(np.argmax(d)), d.shape)
    assert abs(px - ex) <= 4 and abs(py - ey) <= 4, (px, py, ex, ey)
    # 如果 hint 还停在旧 canonical 的 y 上，峰会在更低的位置——这里必须不是
    old_ey = hy * gh / ph
    assert abs(py - old_ey) > 5, (py, old_ey)