"""颜色置信度 / 色斑抑制 / 人脸色校正的单元测试。

这三个函数是"上色可信度"这条链路的核心，都是纯 numpy，不需要模型权重，
所以用合成图直接验证行为（而不是验证某个具体数值）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.colorfix import (  # noqa: E402
    confidence_map,
    confidence_to_png,
    face_color_fix,
    skin_trajectory,
    suppress_blotches,
)


def _flat(L=70.0, h=96, w=96, a=0.0, b=0.0):
    return np.full((h, w), L, np.float32), np.stack(
        [np.full((h, w), a, np.float32), np.full((h, w), b, np.float32)], -1)


def test_texture_is_more_trusted_than_flat():
    """纹理本身就是上色证据：有结构的地方应比大片平坦区可信。"""
    yy, xx = np.mgrid[0:96, 0:96]
    L_tex = (60 + 18 * np.sin(xx / 2.0) * np.cos(yy / 2.0)).astype(np.float32)
    ab_tex = np.stack([np.full_like(L_tex, 8.0), np.full_like(L_tex, 12.0)], -1)
    conf_tex, _ = confidence_map(L_tex, ab_tex, skin_protect=0.0)

    L_flat, ab_flat = _flat(L=70, a=8.0, b=12.0)
    conf_flat, _ = confidence_map(L_flat, ab_flat, skin_protect=0.0)

    assert conf_tex.mean() > conf_flat.mean() + 0.2
    assert conf_tex.mean() > 0.95          # 有结构 + 色相不反向 = 完全可信


def test_opposite_hue_in_flat_area_is_least_trusted():
    """暖调照片里的大片冷斑 = 典型幻觉，置信度要显著低于同区暖色。"""
    yy, xx = np.mgrid[0:96, 0:96]
    # 左侧纹理区是暖色（a>0），用来确定主色调极性
    L = np.full((96, 96), 70.0, np.float32)
    L[:, :24] = 60 + 18 * np.sin(yy[:, :24] / 2.0)
    ab = np.stack([np.full((96, 96), 10.0, np.float32),
                   np.full((96, 96), 14.0, np.float32)], -1)
    warm = ab.copy()
    cool = ab.copy()
    cool[24:, 24:, 0] = -12.0          # 平坦冷斑

    conf_warm, parts = confidence_map(L, warm, skin_protect=0.0)
    conf_cool, _ = confidence_map(L, cool, skin_protect=0.0)

    assert parts["a_ref"] > 0
    assert conf_cool[40:, 40:].mean() < conf_warm[40:, 40:].mean() - 0.25


def test_skin_is_exempted():
    """平坦脸颊不该被当成色斑去色。"""
    L, ab = _flat(L=60.0, a=12.0, b=18.0)      # 肤色带内
    conf_skin, _ = confidence_map(L, ab)
    conf_neutral_hue, _ = confidence_map(L, np.stack(
        [np.full_like(L, -2.0), np.full_like(L, -14.0)], -1))
    assert conf_skin.mean() > conf_neutral_hue.mean()


def test_suppress_zero_strength_is_identity():
    L, ab = _flat(L=70, a=-10, b=8)
    conf, _ = confidence_map(L, ab)
    out = suppress_blotches(ab, conf, strength=0.0)
    assert np.allclose(out, ab)


def test_suppress_pulls_blotch_toward_neutral_and_neighbours():
    """整块冷斑应该被拉回中性/邻域色，而不是原样保留。"""
    h = w = 96
    L = np.full((h, w), 68.0, np.float32)
    L[:12, :] = 40 + 20 * np.sin(np.arange(w) / 2.0)     # 一点纹理，确定主色调
    ab = np.stack([np.full((h, w), 9.0, np.float32), np.full((h, w), 13.0, np.float32)], -1)
    ab[30:80, 30:80, 0] = -13.0                           # 冷斑
    conf, _, aux = confidence_map(L, ab, skin_protect=0.0, return_aux=True)
    out = suppress_blotches(ab, conf, strength=0.9, hue_opp=aux["hue_opp"])

    patch = (slice(40, 70), slice(40, 70))
    assert abs(float(out[patch][..., 0].mean())) < abs(float(ab[patch][..., 0].mean())) - 3.0
    # 高置信区不能被顺手改掉
    assert np.allclose(out[:12], ab[:12], atol=2.0)


def test_confidence_to_png_is_rgba_with_alpha_tracking_confidence():
    PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
    conf = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8)
    data = confidence_to_png(conf)
    assert data[:8] == PNG_MAGIC

    import cv2

    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    assert arr.shape == (8, 8, 4), arr.shape
    assert arr[0, 0, 3] > arr[-1, -1, 3], "低置信处 alpha 应更高（更红）"


def test_face_color_fix_lifts_dark_skin_and_moves_toward_trajectory():
    h = w = 64
    rgb = np.full((h, w, 3), 0.5, np.float32)
    L = np.full((h, w), 38.0, np.float32)                  # 偏暗的脸
    ab = np.stack([np.full((h, w), 20.0, np.float32),
                   np.full((h, w), 8.0, np.float32)], -1)  # 偏橙（b 低 a 高）
    L2, ab2, stats = face_color_fix(rgb, L, ab, lift=0.55, target_L=63.0)

    assert L2.mean() > L.mean() + 2.0, "暗脸要被提亮"
    at, bt = skin_trajectory(np.array([L2.mean()], np.float32))
    assert abs(float(ab2[..., 1].mean()) - float(bt[0])) < abs(float(ab[..., 1].mean()) - float(bt[0])), \
        "b* 要更接近肤色轨迹"
    assert stats["skin_ratio"] > 0.5


def test_face_color_fix_pulls_copper_hair_to_brown():
    h = w = 48
    rgb = np.full((h, w, 3), 0.3, np.float32)
    L = np.full((h, w), 26.0, np.float32)
    ab = np.stack([np.full((h, w), 14.0, np.float32),
                   np.full((h, w), 26.0, np.float32)], -1)   # 铜黄发丝：b >> a
    _, ab2, stats = face_color_fix(rgb, L, ab, hair_strength=1.0)
    assert stats["hair_ratio"] > 0.5
    assert ab2[..., 1].mean() < ab[..., 1].mean() - 5.0


def test_median_handles_even_kernel_and_large_radius():
    """cv2.medianBlur 在 float32 上直接抛错，_median 必须自己扛住。"""
    from app.colorfix import _median

    x = np.random.RandomState(0).rand(32, 32).astype(np.float32)
    for k in (0, 2, 3, 15, 64):
        y = _median(x, k)
        assert y.shape == x.shape and np.isfinite(y).all()

def _snow_scene(red_block: bool = True):
    """雪景红衣：两块都有纹理，但颜色天差地别（强双峰的典型）。"""
    yy, xx = np.mgrid[0:120, 0:120]
    L = np.full((120, 120), 78.0, np.float32)
    L[:, :] += 10.0 * np.sin(yy / 2.5) * np.cos(xx / 2.5)         # 雪面颗粒（够粗才被当证据）
    ab = np.stack([np.zeros((120, 120), np.float32),
                   np.full((120, 120), -1.0, np.float32)], -1)     # 近中性雪
    if red_block:
        L[40:, 40:] = 52.0 + 10.0 * np.sin(yy[40:, 40:] / 2.5)     # 大衣有褶皱
        ab[40:, 40:, 0] = 34.0
        ab[40:, 40:, 1] = 20.0
    return L, ab


def test_multi_peak_keeps_legit_second_color():
    """单峰会把红大衣判成"反向色相"去色，多峰必须保住它。"""
    from app.colorfix import confidence_map

    L, ab = _snow_scene()
    conf_m, parts_m = confidence_map(L, ab, skin_protect=0.0)
    conf_s, _ = confidence_map(L, ab, skin_protect=0.0, hue_multi=False)

    assert parts_m["multi_peak"] is True
    assert parts_m["bc"] > 0.55
    assert len(parts_m["peaks"]) == 2
    coat_m = float(conf_m[70:, 70:].mean())
    coat_s = float(conf_s[70:, 70:].mean())
    assert coat_m > 0.8                     # 红衣在自己的簇里是"正经色"
    assert coat_s < coat_m - 0.2            # 单峰假设下它被判可疑


def test_snow_blotch_still_penalised_under_multi_peak():
    """多峰不能把真色斑一起赦免：雪面上糊一块饱和绿仍要掉置信度。"""
    from app.colorfix import confidence_map

    L, ab = _snow_scene()
    clean, _ = confidence_map(L, ab, skin_protect=0.0)
    dirty_ab = ab.copy()
    dirty_ab[10:30, 10:30, 0] = -22.0
    dirty_ab[10:30, 10:30, 1] = 14.0
    dirty, parts = confidence_map(L, dirty_ab, skin_protect=0.0)
    assert parts["multi_peak"] is True
    assert float(dirty[14:26, 14:26].mean()) < float(clean[14:26, 14:26].mean()) - 0.2


def test_small_cluster_merges_into_dominant():
    """一块平坦色斑只有边缘像素算有纹理，不能让它自己单开一簇来自证清白。"""
    from app.colorfix import _kmeans_ab

    yy, xx = np.mgrid[0:96, 0:96]
    ab = np.stack([np.full((96, 96), 10.0, np.float32),
                   np.full((96, 96), 14.0, np.float32)], -1)
    ab[24:, 24:, 0] = -12.0
    mask = np.zeros((96, 96), bool)
    mask[:, :24] = True                       # 只有左侧条带有纹理
    mask[24:26, 24:] = True                   # 色斑上沿两行（约占 6%，< min_w）
    centers, w = _kmeans_ab(ab, mask, k=2)
    assert centers.shape[0] == 1
    assert abs(float(centers[0, 0]) - 10.0) < 4.0
    assert abs(float(w[0]) - 1.0) < 1e-6


def test_bimodality_coefficient_ordering():
    from app.colorfix import _bimodality

    rs = np.random.RandomState(0)
    normal = rs.randn(4000)
    uniform = rs.rand(4000)
    bimodal = np.concatenate([rs.randn(2000) - 3.0, rs.randn(2000) + 3.0])
    assert _bimodality(normal) < 0.45
    assert _bimodality(uniform) > 0.5
    assert _bimodality(bimodal) > 0.6


def _low_contrast_scene():
    """低对比老照片：全图色度 10 以内、a_ref≈1，中央一块略偏橄榄的平淡区。"""
    yy, xx = np.mgrid[0:120, 0:120]
    L = 62.0 + 8.0 * np.sin(yy / 2.5) * np.cos(xx / 2.5)
    ab = np.stack([np.full((120, 120), 1.2, np.float32),
                   np.full((120, 120), 5.0, np.float32)], -1)
    ab[40:80, 40:80, 0] = -3.0          # 平淡区：色度只有 ~6，谈不上色斑
    ab[40:80, 40:80, 1] = 6.0
    return L.astype(np.float32), ab


def test_dead_min_protects_low_contrast_faint_color():
    """a_ref≈1 时死区只剩 1.7，淡橄榄色也被判离群；绝对下限 ε=5 应把它放回来。"""
    from app.colorfix import confidence_map

    L, ab = _low_contrast_scene()
    _, p0 = confidence_map(L, ab, skin_protect=0.0, dead_min=0.0)
    _, p5 = confidence_map(L, ab, skin_protect=0.0, dead_min=5.0)
    assert p0["a_ref"] < 3.0                   # 低对比前提成立
    assert p5["hue_opp"] < p0["hue_opp"] * 0.5  # 误罚项被砍掉至少一半


def test_dead_min_still_punishes_real_green_blob():
    """ε 不能让真墨绿块逃逸：|a|≈12 的饱和绿在 ε=5 下 hue_opp 仍接近满刑。"""
    from app.colorfix import confidence_map

    L, ab = _low_contrast_scene()
    ab = ab.copy()
    ab[50:70, 50:70, 0] = -12.0
    ab[50:70, 50:70, 1] = 10.0
    conf0, _, aux0 = confidence_map(L, ab, skin_protect=0.0, dead_min=0.0, return_aux=True)
    conf5, _, aux5 = confidence_map(L, ab, skin_protect=0.0, dead_min=5.0, return_aux=True)
    blob = float(aux5["hue_opp"][54:66, 54:66].mean())
    assert blob > 0.6                          # 仍被判为反向色相
    assert float(conf5[54:66, 54:66].mean()) < float(conf5[5:25, 5:25].mean()) - 0.3
    assert float(aux5["hue_opp"][44:76, 44:76].mean()) < float(aux0["hue_opp"][44:76, 44:76].mean()) * 0.6


def test_neutral_skip_bypass_keeps_faint_pixels_untouched():
    """neutral_skip 走"放行"而不是 conf=1：近中性像素原样返回，不参与邻域权重。"""
    from app.colorfix import suppress_blotches

    rs = np.random.RandomState(0)
    ab = (rs.randn(64, 64, 2) * 6.0).astype(np.float32)
    ab[20:40, 20:40] = np.array([1.0, 1.5], np.float32)          # |ab|<5 的近中性块
    ab[0:12, 0:12] = np.array([-18.0, 12.0], np.float32)         # 一块高饱和色斑
    conf = np.ones((64, 64), np.float32)
    conf[0:12, 0:12] = 0.1
    out = suppress_blotches(ab, conf, strength=0.85, neutral_skip=5.0)
    np.testing.assert_allclose(out[20:40, 20:40], ab[20:40, 20:40])   # 淡色原样
    assert abs(float(out[0:12, 0:12, 0].mean())) < abs(float(ab[0:12, 0:12, 0].mean())) * 0.5   # 色斑照压
