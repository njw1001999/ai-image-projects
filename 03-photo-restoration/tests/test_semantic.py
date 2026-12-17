"""语义颜色校验：模板色域 + 按需端点（默认不进主链路）。"""
from __future__ import annotations

import base64
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "tests"))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.semantic import (  # noqa: E402
    PALETTE, check_patches, check_patches_clip, clip_available, overlay_png,
)
from test_api import photo_bytes  # noqa: E402


def _lab(h=64, w=64, L=60.0, a=0.0, b=0.0):
    lab = np.zeros((h, w, 3), np.float32)
    lab[..., 0] = L
    lab[..., 1] = a
    lab[..., 2] = b
    return lab


def test_neutral_and_skin_are_not_flagged():
    lab = _lab(a=2.0, b=1.0)
    assert check_patches(lab, grid=8)["count"] == 0
    skin = _lab(L=65.0, a=14.0, b=19.0)
    assert check_patches(skin, grid=8)["count"] == 0


def test_implausible_saturated_color_is_flagged():
    """紫色毛领这类"任何常见材质都不该有"的颜色要被点名。"""
    lab = _lab(L=45.0, a=38.0, b=-30.0)
    rep = check_patches(lab, grid=16)
    assert rep["count"] > 0
    assert all(f["reason"].startswith("color_far_from_palette") for f in rep["flagged"])
    assert rep["flagged"][0]["nearest"] in {p[0] for p in PALETTE}


def test_highlight_with_chroma_is_flagged():
    lab = _lab(L=93.0, a=-10.0, b=-30.0)        # 高光却明显发蓝（色度 31.6）
    rep = check_patches(lab, grid=16)
    assert rep["count"] > 0


def test_min_chroma_keeps_near_neutral_quiet():
    """近中性灰在任何物体上都合理，不该刷满红框。"""
    lab = _lab(L=55.0, a=6.0, b=6.0)
    assert check_patches(lab, grid=8, min_chroma=12.0)["count"] == 0


def test_overlay_png_is_valid():
    rgb = np.full((40, 40, 3), 0.5, np.float32)
    rep = check_patches(_lab(40, 40, 50.0, 30.0, -28.0), grid=8)
    png = overlay_png(rgb, rep)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_clip_backend_is_honest():
    """没有权重就返回 None（调用方退回模板），不假装分类过。"""
    if clip_available():
        pytest.skip("本机装了 transformers，语义校验走真实 CLIP 路径")
    rgb = np.zeros((32, 32, 3), np.float32)
    assert check_patches_clip(rgb) is None


def test_semantic_endpoint_is_readonly_and_cached(tmp_path):
    settings = Settings(data_dir=tmp_path, db_url=f"sqlite:///{tmp_path/'s.db'}")
    client = TestClient(create_app(settings))

    task_id = client.post("/api/tasks", files={"file": ("old.png", photo_bytes(), "image/png")}
                          ).json()["task_id"]
    stages_before = client.get(f"/api/tasks/{task_id}/stages").json()

    r = client.post(f"/api/tasks/{task_id}/semantic", json={"grid": 16, "tol": 6})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["backend"] == "template" and body["cached"] is False
    assert body["overlay"].startswith("data:image/png;base64,")
    assert base64.b64decode(body["overlay"].split(",", 1)[1])[:8] == b"\x89PNG\r\n\x1a\n"

    again = client.post(f"/api/tasks/{task_id}/semantic", json={"grid": 16, "tol": 6}).json()
    assert again["cached"] is True and again["count"] == body["count"]

    # 关键：语义校验是旁路，不许触发任何阶段重算
    assert client.get(f"/api/tasks/{task_id}/stages").json() == stages_before

def test_portrait_prior_rejects_olive_backdrop():
    """同一块橄榄绿：风景里像草地，人像棚拍里谁都不是——先验必须按场景选。"""
    lab = _lab(h=64, w=64, L=48.0, a=-16.0, b=12.0)
    general = check_patches(lab, grid=16)
    portrait = check_patches(lab, grid=16, face_boxes=[(0, 0, 64, 64)])
    assert general["count"] == 0                 # 通用表里它有 foliage 可解释
    assert portrait["count"] > 0                 # 人像表里没有植物，越界
    assert portrait["scene"] == "portrait"


def test_skin_highlight_in_face_box_is_not_flagged():
    """L≈99 的镜面高光曾被判成"脸偏色"，一条脸 1167 个假框；必须挡掉。"""
    lab = _lab(h=64, w=64, L=99.0, a=0.0, b=-1.0)
    rep = check_patches(lab, grid=8, face_boxes=[(0, 0, 64, 64)])
    assert rep["count"] == 0


def test_amber_band_is_tol4_not_tol_minus_3():
    """琥珀档 = over ∈ (4, 6]：红框仍只给 over>6，提示层放宽到 tol4。"""
    from app.semantic import PALETTE, _nearest_anchor

    amber = None
    red = None
    for a in range(-48, 49, 2):
        for b in range(-48, 49, 2):
            _, over = _nearest_anchor(float(a), float(b), PALETTE)
            if 4.5 < over <= 5.8 and amber is None:
                amber = (a, b)
            if over > 7.0 and red is None:
                red = (a, b)
    assert amber and red
    rep = check_patches(_lab(h=32, w=32, L=55.0, a=float(amber[0]), b=float(amber[1])), grid=16)
    assert rep["count"] == 0 and rep["near_count"] > 0
    rep_red = check_patches(_lab(h=32, w=32, L=55.0, a=float(red[0]), b=float(red[1])), grid=16)
    assert rep_red["count"] > 0
