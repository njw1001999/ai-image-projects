"""颜色置信度与色斑抑制。

DDColor 的失败模式不是"整体偏色"，而是**局部幻觉**：大片低纹理区域（墙面、毛领、
过曝背景）会整块被涂成墨绿/青蓝。这类错误有两个可测量特征：

1. 低结构：原灰度图在该处几乎没有梯度，模型没有视觉证据，只能靠语义先验猜；
2. 色相孤立：与邻域颜色明显不一致（同一件白毛领一半偏黄一半偏绿），
   或色度在一张多为低饱和的照片里异常高。

于是把两件事分开：
- `confidence_map()` 给出 0..1 的可信度，随 ab 一起存进 artifact，前端可直接可视化；
- `suppress_blotches()` 只在低置信处用**邻域高置信颜色的归一化卷积**替换 ab，
  等同"从周围可信区域拉语义色"，不平滑高置信区，也不动结构。

置信度必须在 ab 的计算分辨率（低分辨率网格）上算，因为幻觉就发生在那里；
若等到高分辨率再算，引导滤波的系数上采样会先把错误色扩散开。
"""
from __future__ import annotations

import numpy as np

# 面部肤色轨迹：L* -> (a*, b*)。经验区间，覆盖暗部到高光，
# 用来把"橙褐"拉回自然肤色，而不是所有脸都用同一个 ab。
SKIN_A_SLOPE = -0.07
SKIN_B_SLOPE = 0.10
SKIN_A0, SKIN_B0, SKIN_L0 = 16.0, 16.0, 35.0

# 铜黄发丝：a/b 都偏高且 b 明显大于 a，收敛到深棕
HAIR_AB = (7.0, 11.0)


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    import cv2

    return cv2.GaussianBlur(x.astype(np.float32), (0, 0), max(sigma, 0.5))


def _median(x: np.ndarray, k: int) -> np.ndarray:
    """float 图的 k×k 中值。

    OpenCV 5 的 medianBlur 只接受 8U（1/3/4 通道），float 输入会直接抛
    `src.depth() == CV_8U`；量化到 8U 又会把 ab 精度截到 0.2。这里用反射填充 +
    窗口堆叠取中值，256² 网格上约 10ms，换来无精度损失。
    """
    k = max(3, min(int(k) | 1, 31))
    h, w = x.shape
    pad = k // 2
    padded = np.pad(x.astype(np.float32), ((pad, pad), (pad, pad)), mode="reflect")
    stack = np.stack([padded[dy:dy + h, dx:dx + w]
                      for dy in range(k) for dx in range(k)], axis=0)
    return np.median(stack, axis=0).astype(np.float32)


def _grad_mag(x: np.ndarray) -> np.ndarray:
    import cv2

    gx = cv2.Sobel(x.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(x.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(gx, gy) / 8.0


def _bimodality(x: np.ndarray) -> float:
    """双峰系数 BC=(g1²+1)/(g2+3)，g2 为超额峰度。

    均匀分布 BC≈0.556，单峰正态≈0.33，强双峰可到 0.7 以上。
    用它判断"这张图本来就有两个正经主色"，而不是靠人看图决定参数。
    """
    v = np.asarray(x, dtype=np.float64).ravel()
    if v.size < 64:
        return 0.0
    s = float(v.std())
    if s < 1e-6:
        return 0.0
    z = (v - float(v.mean())) / s
    g1 = float(np.mean(z ** 3))
    g2 = float(np.mean(z ** 4)) - 3.0
    den = g2 + 3.0
    if den <= 1e-3:
        return 1.0
    return float(np.clip((g1 * g1 + 1.0) / den, 0.0, 1.0))


def _kmeans_ab(ab: np.ndarray, mask: np.ndarray, k: int = 2, iters: int = 12,
               min_w: float = 0.08):
    """在 ab 上做确定性 k-means（初始化取中位数 + 最远点，无随机种子）。

    返回 (centers[k,2], weights[k])。两条收敛规则：
    - 中心过近直接合并成加权均值（真实照片里"两个主色"常常只是同一个色的两侧）；
    - 支持度 < `min_w` 的小簇并回最近的大簇。这条是必须的：一块平坦色斑
      只有边缘一圈像素算"有纹理"，那圈像素足够 k-means 单开一簇，色斑就
      自己给自己当锚点、彻底免疫抑制了。有纹理支撑的占比才是"这个色是
      客观存在"的证据，雪地里的红大衣占比大，才留得下来。
    """
    pts = ab[mask] if int(mask.sum()) >= 128 else ab.reshape(-1, 2)
    pts = pts.astype(np.float32)
    if pts.shape[0] < 8:
        return np.median(pts, axis=0)[None], np.ones(1, np.float32)

    centers = [np.median(pts, axis=0)]
    for _ in range(1, max(1, k)):
        d = np.min([((pts - c) ** 2).sum(1) for c in centers], axis=0)
        centers.append(pts[int(np.argmax(d))])
    cen = np.stack(centers).astype(np.float32)

    lab = np.zeros(len(pts), np.int32)
    for _ in range(iters):
        d = ((pts[:, None, :] - cen[None]) ** 2).sum(-1)
        lab = d.argmin(1).astype(np.int32)
        for i in range(cen.shape[0]):
            sel = lab == i
            if int(sel.sum()) > 0:
                cen[i] = pts[sel].mean(0)

    w = np.bincount(lab, minlength=cen.shape[0]).astype(np.float32) / float(len(pts))
    order = np.argsort(-w)
    cen, w = cen[order], w[order]
    while cen.shape[0] > 1 and np.hypot(*(cen[0] - cen[1])) < 4.0:
        m = (cen[:2] * w[:2, None]).sum(0) / max(float(w[:2].sum()), 1e-6)
        cen = np.concatenate([m[None], cen[2:]], 0)
        w = np.concatenate([[w[:2].sum()], w[2:]], 0)

    while cen.shape[0] > 1 and float(w[-1]) < min_w:
        small = cen[-1]
        d = np.hypot(cen[:-1, 0] - small[0], cen[:-1, 1] - small[1])
        j = int(np.argmin(d))
        cen[j] = (cen[j] * w[j] + small * w[-1]) / max(float(w[j] + w[-1]), 1e-6)
        w[j] = w[j] + w[-1]
        cen, w = cen[:-1], w[:-1]
        order = np.argsort(-w)
        cen, w = cen[order], w[order]
    return cen, w


def confidence_map(
    L: np.ndarray,
    ab: np.ndarray,
    edge_ref: float = 4.0,
    tau: float = 10.0,
    sat_ref: float = 22.0,
    med_k: int = 15,
    flat_gain: float = 1.0,
    pal_w: float = 1.05,
    seam_w: float = 0.45,
    white_w: float = 0.40,
    seam_sigma: float = 14.0,
    skin_protect: float = 0.85,
    return_aux: bool = False,
    hue_multi: bool = True,
    peak_k: int = 2,
    bc_thresh: float = 0.55,
    dead_min: float = 0.0,
) -> tuple[np.ndarray, dict]:
    """返回 (conf, parts)。conf: (h,w) 0..1，1 表示颜色可信。

    L: (h,w) 0..100；ab: (h,w,2)。其余参数都是 LAB 单位或权重。

    风险只在**低结构区**成立：纹理本身就是上色证据，皱纹、毛领、木纹这些地方
    DDColor 有据可依，反倒是大片平坦区域最容易凭空涂色。因此各项都乘 `flat`。

    1. `hue_opp`（主项，方向性）：偏离**本图自身主色调极性**的色相。
       用人像照举例——暖调片子里突出一块冷色平坦区，几乎总是上色幻觉；
       反过来同向的暖色再浓也不罚。这一项只罚"反向"，不罚色度大小，
       否则同一件白毛领的暖黄和背景的墨绿会被判成一样可疑。
       参考色 `a_ref` 只从**有纹理的像素**里取，纹理区的颜色是模型有据可依的。
    2. `chroma`：平坦区的绝对色度，作为辅助项，取较小的权重。
    3. `seam`：色度有边而亮度没边。真实物体的色边界通常伴随亮度/纹理变化，
       没有亮度支撑的色边界是模型自己画的；从缝向内按距离衰减。
    4. `white_prior`：L>74 的高光本应接近中性，却带明显色度。
    5. `extreme`：过曝/死黑，模型没有任何颜色证据。

    `skin_protect` 把肤色从主项里豁免：平坦的脸颊是唯一"平坦但颜色重要"的区域，
    而且肤色由 face 阶段单独校正，不该在这里被去色。
    """
    import cv2

    Lf = L.astype(np.float32)
    abf = ab.astype(np.float32)
    a0, b0 = abf[..., 0], abf[..., 1]
    C = np.linalg.norm(abf, axis=-1)

    energy = _blur(_grad_mag(Lf), 1.5)                  # 抗胶片颗粒
    flat = np.exp(-(energy / max(edge_ref, 1e-3) * 2.0) ** 2)   # 无结构 -> 1
    trust = (flat < 0.5)                                # 有结构 = 有证据

    # ---- 主色调：单峰给一根"极性"，多峰给每块区域各自的"正经色" ----
    # 单峰假设在雪景红衣这类图上必然出错：全图只有一个 a_ref，红衣会被判成
    # "反向色相"，自动修复于是把好好的红衣服去色。2 簇聚类后，每个像素只跟
    # **它自己所属的那一簇**比，偏离才算可疑，红衣与雪各自都算正常。
    bc = _bimodality(a0[trust] if int(trust.sum()) > 64 else a0)
    if hue_multi:
        centers, cw = _kmeans_ab(abf, trust, k=max(1, int(peak_k)))
        d2 = ((abf[..., None, :] - centers[None, None, :, :]) ** 2).sum(-1)   # h,w,k
        idx = d2.argmin(-1)
        a_ref_map = centers[idx, 0].astype(np.float32)
        b_ref_map = centers[idx, 1].astype(np.float32)
    else:                                                    # 消融用：强制单峰
        a_c = float(np.median(a0[trust])) if int(trust.sum()) > 64 else float(np.median(a0))
        b_c = float(np.median(b0[trust])) if int(trust.sum()) > 64 else float(np.median(b0))
        centers = np.array([[a_c, b_c]], np.float32)
        cw = np.ones(1, np.float32)
        a_ref_map = np.full_like(a0, a_c)
        b_ref_map = np.full_like(b0, b_c)

    a_ref = float((centers[:, 0] * cw).sum())
    b_ref = float((centers[:, 1] * cw).sum())
    # 强双峰 = 这张图本来就有多个正经主色，单主色调的"色相锁定"不再适用，
    # 抑制强度由调用方自适应下调，只留"孤立大饱和块去色"这条兜底
    multi_peak = bool(hue_multi and centers.shape[0] > 1 and bc >= bc_thresh)

    sign = np.where(a_ref_map >= 0, 1.0, -1.0).astype(np.float32)
    # 橄榄象限（a 反向、b 仍为正）是 DDColor 在过曝/低证据区的典型产物：
    # 真实的冷色物体（蓝衣、蓝天）b 会是负的。所以只对橄榄象限判满刑，
    # 其他反向色相只按 25% 计——这样不会因为"照片里有蓝色"就整体去色。
    olive = ((a0 - a_ref_map) * sign < 0) & (b0 > 0)
    # 死区：允许围绕所属簇自然波动（|a_ref| 的 0.6 倍）先不罚。
    # 没有死区时，a_ref 只有 5 的暖调照片里，毛领那种 a≈0 的正常像素
    # 也会被判成"反向"，热区就糊满整张图。
    # `dead_min`：绝对下限。低对比图上 a_ref≈0 时 0.6|a_ref|+1 会塌到 ~1，
    # 于是任何一点偏橄榄向的正常淡色都被判成离群——死区必须有个底。
    dead = np.maximum(0.6 * np.abs(a_ref_map) + 1.0, dead_min)
    hue_opp = np.clip(((a_ref_map - a0) * sign - dead) / max(tau, 1e-3), 0.0, 1.0)
    hue_opp = hue_opp * (0.25 + 0.75 * olive.astype(np.float32))

    # 兜底：不管聚出几簇，**橄榄象限的平坦块**一律按"反向色相"处理。
    # 多峰锚点是逐簇的，而色斑自己也可能凑够支持度把锚点带偏：毛领/背景这类
    # 大片暗黄（a<0, b>0）会把一簇的锚点拉到 b≈20，之后真正的墨绿块在 a 上
    # 反而"更靠冷侧、与自己这簇同向"，就被赦免了。这一项用全局参考再判一次，
    # 只覆盖橄榄象限（b>0），真实冷色物体（蓝天蓝衣 b<0）不受影响。
    a_ref_g = float(np.median(a0[trust])) if int(trust.sum()) > 64 else float(np.median(a0))
    b_ref_g = float(np.median(b0[trust])) if int(trust.sum()) > 64 else float(np.median(b0))
    sign_g = 1.0 if a_ref_g >= 0 else -1.0
    olive_g = ((a0 - a_ref_g) * sign_g < 0) & (b0 > 0) & (a0 < -2.0)
    hg = np.clip(((a_ref_g - a0) * sign_g - max(0.6 * abs(a_ref_g) + 1.0, dead_min)) / max(tau, 1e-3),
                 0.0, 1.0) * olive_g.astype(np.float32)
    hue_opp = np.maximum(hue_opp, 0.85 * hg).astype(np.float32)

    # 相对所属簇"色度异常高的孤立块"：多峰图里这是唯一还能用的判据
    # （雪地上一块饱和墨绿，色相正常不了、色度也不该这么高）。
    c_ref_map = np.hypot(a_ref_map, b_ref_map)
    chroma_excess = np.clip((C - c_ref_map - 10.0) / 15.0, 0.0, 1.0).astype(np.float32)

    # 肤色豁免：LAB 肤色带，羽化后当作 0..1 的保护权重
    skin = ((a0 > 5.0) & (a0 < 32.0) & (b0 > 5.0) & (b0 < 34.0) & (Lf > 22.0)).astype(np.float32)
    skin = np.clip(_blur(skin, 2.0), 0.0, 1.0) * skin_protect

    chroma = np.clip(C / max(sat_ref, 1e-3), 0.0, 1.0)

    # 色缝：色度有边、亮度没边 -> 幻觉边界
    gL = _grad_mag(Lf)
    gC = np.hypot(_grad_mag(a0), _grad_mag(b0))
    seam = ((gC > 1.2) & (gL < 1.6)).astype(np.uint8)
    # 只保留**成片**的色缝：散点色边（胶片颗粒、JPEG 振铃）经过距离变换后
    # 会让几乎每个像素都"离缝很近"，这一项就退化成了全图惩罚。
    seam = cv2.morphologyEx(seam, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab_seam, stats_seam, _ = cv2.connectedComponentsWithStats(seam, connectivity=8)
    keep = np.zeros_like(seam)
    for i in range(1, n):
        if stats_seam[i, cv2.CC_STAT_AREA] >= 0.002 * seam.size:
            keep[lab_seam == i] = 1
    seam = keep
    dist = cv2.distanceTransform(1 - seam, cv2.DIST_L2, 5) if seam.any() else np.full_like(Lf, 1e3)
    seam_pen = np.exp(-dist / max(seam_sigma, 1.0))

    white_prior = np.clip((Lf - 74.0) / 18.0, 0.0, 1.0)
    extreme = np.clip(np.maximum((Lf - 90.0) / 10.0, (10.0 - Lf) / 10.0), 0.0, 1.0)

    # 纹理只能"降罪"不能"免罪"：DDColor 在毛领、发丝这种有纹理的地方也会整片涂绿，
    # 所以反向色相项只按 grade 打折，不像其他项那样乘 flat 直接归零。
    grade = 0.3 + 0.7 * flat
    blob = ((1.0 - skin) * (flat_gain * pal_w * hue_opp * grade
                            + 0.35 * chroma * flat
                            + 0.28 * chroma_excess
                            + seam_w * flat * seam_pen
                            + white_w * white_prior * chroma * flat)
            + 0.45 * extreme * (1.0 - skin))
    conf = np.clip(1.0 - blob, 0.0, 1.0).astype(np.float32)

    parts = {
        "flat": float(flat.mean()),
        "a_ref": round(a_ref, 1),
        "b_ref": round(b_ref, 1),
        "peaks": [[round(float(c[0]), 1), round(float(c[1]), 1), round(float(w), 3)]
                  for c, w in zip(centers, cw)],
        "bc": round(float(bc), 3),
        "multi_peak": multi_peak,
        "hue_opp": float(hue_opp.mean()),
        "chroma": float(chroma.mean()),
        "chroma_excess": float(chroma_excess.mean()),
        "skin": float(skin.mean()),
        "seam": float(seam_pen.mean()),
        "extreme": float(extreme.mean()),
        "conf_mean": float(conf.mean()),
        "low_ratio": float((conf < 0.35).mean()),
    }
    _ = med_k
    if return_aux:
        # hue_opp 是"反向色相"的逐像素强度，抑制阶段据此决定往灰走还是往邻域走：
        # 反向色相意味着"我们不知道它该是什么色"，此时借邻域色会把错误再刷一遍。
        # anchor 是逐像素的簇色相，色相锁定按像素各自的锚点旋转（多峰图才能用）。
        return conf, parts, {"hue_opp": hue_opp, "flat": flat, "skin": skin,
                             "anchor": np.stack([a_ref_map, b_ref_map], -1),
                             "chroma_excess": chroma_excess}
    return conf, parts


def suppress_blotches(ab: np.ndarray, conf: np.ndarray, strength: float = 0.85,
                      sigma_ratio: float = 0.10, floor: float = 0.15,
                      neutral_w: float = 0.35, hue_opp: np.ndarray | None = None,
                      neutral_hue: float = 0.55, hue_anchor: tuple[float, float] | None = None,
                      hue_lock: float = 0.0, neutral_skip: float = 0.0) -> np.ndarray:
    """低置信区用邻域高置信颜色做归一化卷积替换（push-pull 填充）。

    目标色由两部分组成：邻域"语义色"（push-pull 加权均值）与中性灰。
    只用邻域会把整块色斑原样搬回来（周围也是斑），只用中性灰又把本来正确的
    浅色皮肤/木纹洗白，所以按置信度混合。

    `hue_opp`（逐像素的反向色相强度）会把混合往中性灰再推一把：色相与全图
    主色调反着来，说明模型不是"猜偏了"而是"没证据"，这时借邻域色只会把
    错误刷第二遍。渐变/交界处仍保留邻域色，过渡才不硬。

    `hue_anchor` + `hue_lock`：**只转色相、不动色度模长**。毛领阴影被涂成
    橄榄黄绿时（a<0、b 很大），去色会把毛领的层次一起洗掉，而把色相旋回
    本图主色调（奶油暖黄）既去掉绿偏又保住明暗层次——这也是调色师的做法。

    strength=0 原样返回；conf 直接当作保留权重，高置信像素几乎不被改动。
    """
    if strength <= 0:
        return ab.astype(np.float32)
    h, w = conf.shape
    sigma = max(2.0, sigma_ratio * max(h, w))
    c = np.clip(1.0 - strength * (1.0 - conf), floor, 1.0).astype(np.float32)

    # 邻域先验的权重用 conf²，而不是保留系数 c：
    # 大块色斑会让"邻域"本身也是斑，用 c 当权重等于拿污染数据修污染；
    # conf² 把低置信像素的贡献压到接近 0，先验就只来自真有纹理证据的地方。
    wt = np.clip(conf, 0.0, 1.0) ** 2
    num = np.stack([_blur(ab[..., 0] * wt, sigma), _blur(ab[..., 1] * wt, sigma)], -1)
    den = _blur(wt, sigma)[..., None] + 1e-6
    prior = num / den

    mix = neutral_w * (1.0 - conf)
    if hue_opp is not None:
        mix = mix + neutral_hue * np.clip(hue_opp, 0.0, 1.0) * (1.0 - c)
    mix = np.clip(mix, 0.0, 0.92)[..., None]
    target = prior * (1.0 - mix)
    out = (c[..., None] * ab.astype(np.float32) + (1.0 - c[..., None]) * target).astype(np.float32)

    if hue_anchor is not None and hue_lock > 0:
        anchor = np.asarray(hue_anchor, dtype=np.float32)
        if anchor.ndim == 1:                                  # 单峰：一个全局锚
            if float(np.hypot(*anchor[:2])) <= 2.0:           # 主色调本身太灰就不锚
                return out
            theta0 = np.float32(np.arctan2(anchor[1], anchor[0]))
            ok = np.ones_like(c, dtype=bool)
        else:                                                 # 多峰：逐像素锚点
            a_anchor, b_anchor = anchor[..., 0], anchor[..., 1]
            theta0 = np.arctan2(b_anchor, a_anchor)
            ok = np.hypot(a_anchor, b_anchor) > 2.0
        A, B = out[..., 0], out[..., 1]
        theta = np.arctan2(B, A)
        d = np.arctan2(np.sin(theta - theta0), np.cos(theta - theta0))
        wrot = np.clip(hue_lock * (1.0 - c), 0.0, 1.0)
        if hue_opp is not None:
            wrot = wrot * np.clip(hue_opp, 0.0, 1.0)
        wrot = np.where(ok, wrot, 0.0)
        th = theta - wrot * d
        r = np.hypot(A, B)
        out = np.stack([r * np.cos(th), r * np.sin(th)], -1).astype(np.float32)
    # 近中性跳过：|ab|<neutral_skip 的像素本来就很淡，谈不上"色斑"，原样放行。
    # 注意是**直接放行**而不是把它们当高置信（conf=1 会让它们在邻域先验里
    # 权重变大，把周围有色像素往灰拉——实测 c_keep 反而降了）。
    if neutral_skip > 0:
        C0 = np.hypot(ab[..., 0], ab[..., 1])
        out = np.where((C0 < neutral_skip)[..., None], ab.astype(np.float32), out).astype(np.float32)
    return out


def skin_trajectory(L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """按亮度给自然肤色目标 ab，暗部略偏红、亮部略偏黄。"""
    a = SKIN_A0 + SKIN_A_SLOPE * (L - SKIN_L0)
    b = SKIN_B0 + SKIN_B_SLOPE * (L - SKIN_L0)
    return a.astype(np.float32), b.astype(np.float32)


def face_color_fix(
    rgb_crop: np.ndarray,
    L_crop: np.ndarray,
    ab_crop: np.ndarray,
    lift: float = 0.5,
    target_L: float = 62.0,
    skin_strength: float = 0.75,
    hair_strength: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """修正一张人脸裁剪的亮度与肤色，返回 (L, ab, stats)。

    两件事分开做：
    - 亮度：按人脸中位 L* 往 `target_L` 抬（暗部抬得多），只加不减，避免把正常曝光压暗；
    - 颜色：肤色像素拉向 `skin_trajectory`；铜黄发丝（L 低且 b 明显大于 a）收敛到深棕。
    只在人脸框内生效，发丝判定额外限 L<36，避免碰到嘴唇（a 高 b 低）。
    """
    import cv2

    Lf = L_crop.astype(np.float32).copy()
    abf = ab_crop.astype(np.float32).copy()
    h, w = Lf.shape
    L0 = Lf.copy()                       # 原始亮度：发丝/皮肤判定都基于它，不看抬亮后的值

    # 皮肤候选：LAB 里 a/b 落在肤色带内即可，不依赖 RGB 的 YCrCb 阈值
    a0, b0 = abf[..., 0].copy(), abf[..., 1].copy()

    # 发丝先判：铜黄发丝的 a/b 其实落在肤色带里，若不先摘出去，
    # 它会被当成皮肤一起抬亮、一起拉向肤色轨迹——用户看到的"铜黄"正是这么来的。
    # 用 b-a 的间隙区分：发丝 b 明显大于 a（黄褐），肤色 b 与 a 接近。
    hair = (((b0 - a0) > 8.0) & (b0 > 12.0) & (L0 < 42.0) & (L0 > 6.0)).astype(np.float32)
    hair = np.clip(_blur(hair, max(2.0, 0.015 * max(h, w))), 0.0, 1.0)

    skin = ((a0 > 4.0) & (a0 < 30.0) & (b0 > 6.0) & (b0 < 34.0) & (L0 > 25.0)).astype(np.float32)
    skin = np.clip(_blur(skin, max(2.0, 0.02 * max(h, w))), 0.0, 1.0) * (1.0 - hair)

    med = float(np.median(Lf[skin > 0.5])) if (skin > 0.5).any() else float(np.median(Lf))
    gain = max(0.0, target_L - med) / 100.0

    # 亮度：先按中位差整体抬，再给暗部一点 gamma 补偿（等价于阴影提亮）
    Lf = Lf + 100.0 * gain * lift * skin
    gamma = 1.0 - 0.12 * lift
    Lf = np.where(skin > 0.05, 100.0 * np.power(np.clip(Lf / 100.0, 0.0, 1.0), gamma),
                  Lf)
    Lf = np.clip(Lf, 0.0, 100.0)

    # 肤色：沿亮度轨迹拉 ab
    at, bt = skin_trajectory(Lf)
    ws = (skin_strength * skin)[..., None]
    abf = abf * (1 - ws) + np.stack([at, bt], -1) * ws

    # 发丝收敛到深棕，且不跟着抬亮走（保持深色才像头发）
    wh = (hair_strength * hair)[..., None]
    abf = abf * (1 - wh) + np.array(HAIR_AB, np.float32) * wh

    stats = {
        "skin_ratio": float(skin.mean()),
        "hair_ratio": float((hair > 0.5).mean()),
        "L_before": round(med, 2),
        "L_after": round(float(np.median(Lf[skin > 0.5])) if (skin > 0.5).any() else float(np.median(Lf)), 2),
        "ab_before": [round(float(a0[skin > 0.5].mean()), 2), round(float(b0[skin > 0.5].mean()), 2)] if (skin > 0.5).any() else [0, 0],
        "ab_after": [round(float(abf[..., 0][skin > 0.5].mean()), 2), round(float(abf[..., 1][skin > 0.5].mean()), 2)] if (skin > 0.5).any() else [0, 0],
    }
    _ = rgb_crop  # 保留入参以便将来用 RGB 做更细的语义分割
    return Lf, abf.astype(np.float32), stats


def confidence_to_png(conf: np.ndarray, top_frac: float = 0.08) -> bytes:
    """置信度可视化：**带 alpha 的暖红热区**，只标出本图最不可信的那一小块。

    用分位数而不是绝对阈值：照片之间"整体有多难"差异极大，固定阈值会让
    有些图糊满红色、有些图一片透明。按分位取 top_frac（默认最不可信的 8%），
    热区永远稀疏、永远指向最该复核的地方；前端只要把它当普通 PNG 叠上去。
    """
    import cv2

    c = np.clip(conf.astype(np.float32), 0.0, 1.0)
    thr = float(np.quantile(c, max(0.0, min(1.0 - top_frac, 1.0)))) if c.size else 0.0
    thr = max(thr, 1e-3)
    vis = np.clip((thr - c) / thr, 0.0, 1.0) ** 1.1

    rgba = np.zeros(c.shape + (4,), np.uint8)
    rgba[..., 0] = 235
    rgba[..., 1] = (58 + 80 * (1.0 - vis)).astype(np.uint8)
    rgba[..., 2] = 40
    rgba[..., 3] = (110 * vis).astype(np.uint8)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    if not ok:
        raise RuntimeError("png encode failed")
    return buf.tobytes()
