"""评测：合成退化 -> 跑流水线 -> PSNR/SSIM/ΔE00/LPIPS + 消融 + hint 局部性。

消融分组（基线之外四组）：
- `no_face`：关掉 GFPGAN 人脸增强
- `no_post`：关掉 LAB 后处理
- `sr_first`：ESRGAN 前置（先超分，再修复）
- `lama_last`：LaMa 后置（修复放到人脸增强之后）

记录：逐阶段耗时 + 缓存命中率、hint 前后 ΔE00 及半径外占比、身份相似度分布
（分位数，不是均值）、随机种子与 model_ver/参数哈希。

用法：
    python eval/run_eval.py --images path/to/color_photos --out eval/results
不给 --images 时用程序生成的彩图跑通链路（数值无参考意义，只验证管线）。
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import cv2  # noqa: E402
from PIL import Image  # noqa: E402

from app.config import Settings, canonical_json, default_params  # noqa: E402
from app.db import DB  # noqa: E402
from app.lab import lab_to_rgb, l_to_gray_srgb, rgb_to_l, rgb_to_lab  # noqa: E402
from app.metrics import colorfulness, delta_e_00, lpips, psnr, ssim  # noqa: E402
from app.orchestrator import _input_key, add_hints, create_task, finalize  # noqa: E402
from app.stages import STAGES, make_ctx  # noqa: E402
from app.storage import ArtifactStore  # noqa: E402

SEED = 11

# 每个阶段的依赖映射：key 是 stage 函数读取的 dep 名，value 是上游阶段名。
BASELINE_CHAIN = [
    ("preprocess", {"source": "source"}),
    ("inpaint", {"preprocess": "preprocess"}),
    ("sr", {"inpaint": "inpaint"}),
    ("colorize", {"preprocess": "preprocess"}),
    ("composite", {"sr": "sr", "colorize": "colorize"}),
    ("face", {"composite": "composite", "sr": "sr"}),
    ("post", {"face": "face"}),
]

# ESRGAN 前置：sr 直接吃 canonical，修复接到超分产物上。
SR_FIRST_CHAIN = [
    ("preprocess", {"source": "source"}),
    ("sr", {"src": "preprocess"}),
    ("inpaint", {"preprocess": "preprocess", "src": "sr"}),
    ("colorize", {"preprocess": "preprocess"}),
    ("composite", {"sr": "sr", "colorize": "colorize"}),
    ("face", {"composite": "composite", "sr": "sr"}),
    ("post", {"face": "face"}),
]

# LaMa 后置：先超分/上色/人脸，修复最后接到人脸产物上。
LAMA_LAST_CHAIN = [
    ("preprocess", {"source": "source"}),
    ("sr", {"src": "preprocess"}),
    ("colorize", {"preprocess": "preprocess"}),
    ("composite", {"sr": "sr", "colorize": "colorize"}),
    ("face", {"composite": "composite", "sr": "sr"}),
    ("inpaint", {"preprocess": "preprocess", "src": "face"}),
    ("post", {"face": "inpaint"}),
]

ORDERS = {
    "full": BASELINE_CHAIN,
    "no_face": BASELINE_CHAIN,
    "no_post": BASELINE_CHAIN,
    "sr_first": SR_FIRST_CHAIN,
    "lama_last": LAMA_LAST_CHAIN,
    "hue_single": BASELINE_CHAIN,
}

VARIANTS = {
    "full": {},
    "no_face": {"face": {"enabled": False}},
    "no_post": {"post": {"enabled": False}},
    "sr_first": {},
    "lama_last": {},
    # 单峰 vs 多峰：只换色相锚点的取法，其余完全一致。
    # 强双峰图（雪景红衣）上两者的 ΔE₀₀ 与"非主色区被去色"的比例应该分开，
    # 否则这个改动在论文里讲不清贡献。
    "hue_single": {"composite": {"blotch_hue_multi": False}},
}


# 真实彩色照片（data/demo/ref_color，6 张户外/人像/街景）LAB 色度中位均值 24.3；
# 初版 procedural_gt 的色度中位是 38.1（约 1.57×），过艳——所有 ΔE₀₀/washout 都被它拉坏。
# 这里把 ab 等比缩到目标中位 24（L 不变：灰度/退化流程不动，也不引入新的高光裁切），
# 于是 GT 的色度分布回到"正常彩照"量级。见 scripts/diag_gt_chroma.py。
GT_CHROMA_MEDIAN = 24.0


def procedural_gt(w: int = 480, h: int = 360) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 0.45 + 0.25 * np.sin(xx / 55.0)
    g = 0.40 + 0.22 * np.cos(yy / 48.0)
    b = 0.35 + 0.20 * np.sin((xx + yy) / 70.0)
    rgb = np.stack([r, g, b], -1)
    cv2.circle(rgb, (int(w * 0.62), int(h * 0.38)), int(min(w, h) * 0.18), (0.85, 0.62, 0.5), -1)
    cv2.rectangle(rgb, (int(w * 0.1), int(h * 0.55)), (int(w * 0.4), int(h * 0.9)), (0.25, 0.45, 0.7), -1)
    rgb = np.clip(rgb, 0, 1)
    lab = rgb_to_lab(rgb.astype(np.float32))
    c = np.hypot(lab[..., 1], lab[..., 2])
    k = GT_CHROMA_MEDIAN / max(float(np.median(c)), 1e-3)
    lab[..., 1] *= k
    lab[..., 2] *= k
    return lab_to_rgb(lab)


def degrade(gt: np.ndarray, scale: int = 2) -> bytes:
    """彩色 GT -> 灰度 + 划痕 + 降采样 + 噪声，模拟老照片。种子固定为 SEED。"""
    L = rgb_to_l(gt)
    gray = l_to_gray_srgb(L)
    h, w = gray.shape[:2]
    small = cv2.resize(gray, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    rng = np.random.default_rng(SEED)
    small = np.clip(small + rng.normal(0, 0.012, small.shape), 0, 1)
    for _ in range(6):
        x0, y0 = rng.integers(0, small.shape[1]), rng.integers(0, small.shape[0])
        x1, y1 = x0 + rng.integers(-80, 80), y0 + rng.integers(40, 140)
        cv2.line(small, (int(x0), int(y0)), (int(x1), int(y1)), float(rng.uniform(0.88, 1.0)), 1)
    buf = io.BytesIO()
    Image.fromarray((np.clip(small, 0, 1) * 255).astype(np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def load_result(store: ArtifactStore, key: str) -> np.ndarray:
    arr = cv2.imread(str(store.path(key) / "image.png"), cv2.IMREAD_COLOR)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def _percentiles(sims: list[float]) -> dict:
    if not sims:
        return {"n": 0}
    a = np.asarray(sims, dtype=float)
    return {
        "n": int(a.size),
        "min": round(float(a.min()), 3),
        "p25": round(float(np.percentile(a, 25)), 3),
        "p50": round(float(np.percentile(a, 50)), 3),
        "p75": round(float(np.percentile(a, 75)), 3),
        "max": round(float(a.max()), 3),
    }


def run_chain(ctx, db: DB, store: ArtifactStore, png: bytes, tag: str,
              overrides: dict, chain: list[tuple[str, dict]]):
    """按给定链执行阶段，返回结果图、逐阶段耗时、命中标记、人脸相似度列表。"""
    task_id = create_task(db, store, png, f"{tag}.png", overrides)
    task = db.get_task(task_id)
    done: dict[str, str] = {}
    timing: dict[str, float] = {}
    hits: dict[str, bool] = {}
    sims: list[float] = []

    for stage, dep_map in chain:
        deps = {name: (task["source_key"] if up == "source" else done[up])
                for name, up in dep_map.items()}
        adapter_version = ctx.adapters[stage].fingerprint() if stage in ctx.adapters else None
        key, _inputs = _input_key(stage, task["params"], deps, task["source_key"], adapter_version)
        hit = store.exists(key)
        hits[stage] = hit

        if not db.has_run(task_id, stage, key):
            db.enqueue(task_id, stage, key, deps)
        row = db.q(
            "SELECT * FROM stage_runs WHERE task_id=? AND stage=? AND input_key=?",
            (task_id, stage, key), fetch="one")
        db.claim_one(int(row["id"]))

        t0 = datetime.now()
        run = {"id": row["id"], "task_id": task_id, "stage": stage, "input_key": key,
               "deps": json.dumps(deps, sort_keys=True), "params": task["params"]}
        key, meta = STAGES[stage](ctx, task, run, deps)
        db.complete(int(row["id"]), key)
        db.add_artifact(key, task_id, stage, str(store.path(key)), meta or {})
        done[stage] = key
        timing[stage] = (datetime.now() - t0).total_seconds()

        if stage == "face":
            for f in meta.get("faces", []):
                sims.append(float(f["sim"]))

    final = db.latest_done(task_id, "post")
    if not final:
        raise RuntimeError(f"{tag}: no post artifact")
    return task_id, load_result(store, final["output_key"]), timing, hits, sims


def evaluation(gt: np.ndarray, pred: np.ndarray) -> dict:
    if pred.shape[:2] != gt.shape[:2]:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
    lab_gt, lab_pred = rgb_to_lab(gt), rgb_to_lab(pred)
    d = delta_e_00(lab_gt, lab_pred)
    c_gt = np.hypot(lab_gt[..., 1], lab_gt[..., 2])
    c_pred = np.hypot(lab_pred[..., 1], lab_pred[..., 2])
    # 去色率：GT 明确有颜色的地方，预测被洗到一半以下的比例。
    # 这就是"单峰色相锁定把红大衣洗掉"在数字上的样子——它不会明显抬高 ΔE₀₀
    # （中性色对彩色的 ΔE 也不算爆），必须单独看这一列。
    colored = c_gt > 12.0
    washout = float((c_pred[colored] < 0.5 * c_gt[colored]).mean()) if colored.any() else 0.0
    out = {
        "psnr": round(psnr(gt, pred), 3),
        "ssim": round(ssim(gt, pred), 4),
        "de00_mean": round(float(d.mean()), 3),
        "de00_p95": round(float(np.percentile(d, 95)), 3),
        "colorfulness": round(colorfulness(pred), 4),
        "washout": round(washout, 4),
    }
    lp = lpips(gt, pred)
    if lp is not None:
        out["lpips"] = round(lp, 4)
    return out


def semantic_vs_gt(gt: np.ndarray, pred: np.ndarray, grid: int = 16) -> dict:
    """语义校验的命中率：GT 里"颜色真的错了"的 patch，是否被红色/琥珀色标出来。

    这里用 GT 当裁判：patch 的 ΔE₀₀ > 6 就算"这块颜色确实不对"。语义层只做提示，
    所以报 precision / recall 两组，不合成一个 F1 糊过去。
    """
    from app.semantic import check_patches

    if pred.shape[:2] != gt.shape[:2]:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
    lab_gt, lab_pred = rgb_to_lab(gt), rgb_to_lab(pred)
    rep = check_patches(lab_pred, grid=grid, tol=6.0, max_flags=100000)  # 评测要全量，UI 才截断
    step = max(4, int(grid))
    h, w = pred.shape[:2]
    wrong = set()
    for y in range(0, h, step):
        for x in range(0, w, step):
            if float(delta_e_00(lab_gt[y:y + step, x:x + step],
                                lab_pred[y:y + step, x:x + step]).mean()) > 6.0:
                wrong.add((x, y))
    hit = {(f["x"], f["y"]) for f in rep["flagged"]}
    near = {(f["x"], f["y"]) for f in rep["near_miss"]}
    tp = len(hit & wrong)
    return {
        "flagged": len(hit), "near": len(near), "wrong_patches": len(wrong),
        "precision": round(tp / max(len(hit), 1), 3),
        "recall": round(tp / max(len(wrong), 1), 3),
        "precision_with_near": round(len((hit | near) & wrong) / max(len(hit | near), 1), 3),
        "recall_with_near": round(len((hit | near) & wrong) / max(len(wrong), 1), 3),
    }


def hint_locality(ctx, db, store, task_id: str, base: np.ndarray, radius_ratio: float = 0.2) -> dict:
    # hint 坐标必须落在 canonical（超分前）坐标系里，不能用输出图尺寸
    pre = db.latest_done(task_id, "preprocess")
    cw, ch = store.meta(pre["output_key"])["size"]
    add_hints(ctx, task_id, [{"x": cw * 0.5, "y": ch * 0.45, "color": "#c8875a"}])
    # 复用 advance 之后的内联执行：直接重算 colorize/composite/face/post 轻活
    from app.orchestrator import advance, run_task_inline

    advance(ctx, task_id)
    run_task_inline(ctx, task_id)
    finalize(ctx, task_id)
    task = db.get_task(task_id)
    hinted = load_result(store, task["result_key"])
    h, w = base.shape[:2]
    if hinted.shape[:2] != (h, w):
        hinted = cv2.resize(hinted, (w, h), interpolation=cv2.INTER_AREA)
    d = delta_e_00(rgb_to_lab(base), rgb_to_lab(hinted))
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h * 0.45, w * 0.5
    r = radius_ratio * float(np.hypot(h, w))
    outside = ((yy - cy) ** 2 + (xx - cx) ** 2) > r * r
    return {
        "de00_max": round(float(d.max()), 3),
        "de00_mean": round(float(d.mean()), 3),
        "outside_ratio_gt2": round(float((d[outside] > 2.0).mean()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=str, default="")
    ap.add_argument("--out", type=str, default=str(ROOT / "eval" / "results"))
    ap.add_argument("--limit", type=int, default=5)
    args = ap.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    settings = Settings(data_dir=ROOT / "data")
    settings.ensure()
    db = DB(settings.resolved_db_url)
    store = ArtifactStore(settings.artifact_dir)
    ctx = make_ctx(db, store, default_params(), settings.data_dir)

    items = []
    if args.images:
        for p in sorted(Path(args.images).glob("*"))[: args.limit]:
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                items.append((p.stem, rgb))
    if not items:
        print("[eval] 未提供 --images，使用程序生成的彩图（仅验证链路）")
        items = [(f"synthetic_{i}", procedural_gt(480 + i * 20, 360)) for i in range(2)]

    # 模型指纹 + 参数哈希：随结果落盘，保证每组消融可复现。
    fingerprints = {k: v.fingerprint() for k, v in ctx.adapters.items()}
    param_hash = hashlib.sha256(canonical_json(default_params()).encode()).hexdigest()[:16]

    rows = []
    agg: dict[str, dict] = {}
    for name, gt in items:
        png = degrade(gt, scale=2)
        for variant, overrides in VARIANTS.items():
            chain = ORDERS[variant]
            task_id, pred, timing, hits, sims = run_chain(
                ctx, db, store, png, f"{name}_{variant}", overrides, chain)
            metrics = evaluation(gt, pred)
            metrics.update({"image": name, "variant": variant,
                            "timing_sec": {k: round(v, 3) for k, v in timing.items()},
                            "cache_hits": hits,
                            "identity_sim": _percentiles(sims)})
            if variant == "full":
                metrics["hint_locality"] = hint_locality(ctx, db, store, task_id, pred)
                metrics["semantic"] = semantic_vs_gt(gt, pred)
            rows.append(metrics)

            bucket = agg.setdefault(variant, {"timing": {}, "hits": {}, "sims": []})
            for stage, sec in timing.items():
                bucket["timing"].setdefault(stage, []).append(sec)
            for stage, hit in hits.items():
                bucket["hits"].setdefault(stage, []).append(bool(hit))
            bucket["sims"].extend(sims)
            print(name, variant, metrics)

    summary = {
        "seed": SEED,
        "gt_chroma_median": GT_CHROMA_MEDIAN,
        "param_hash": param_hash,
        "adapters": fingerprints,
        "per_variant": {
            v: {
                "timing_mean_sec": {k: round(float(np.mean(x)), 3) for k, x in b["timing"].items()},
                "cache_hit_rate": {k: round(float(np.mean(x)), 3) for k, x in b["hits"].items()},
                "identity_sim": _percentiles(b["sims"]),
            }
            for v, b in agg.items()
        },
    }

    (outdir / "results.json").write_text(
        json.dumps({"rows": rows, "summary": summary}, ensure_ascii=False, indent=2), "utf-8")

    cols = ["image", "variant", "psnr", "ssim", "de00_mean", "de00_p95", "colorfulness", "washout"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "-")) for c in cols) + " |")
    (outdir / "results.md").write_text("\n".join(lines), "utf-8")
    print(f"[eval] wrote {outdir/'results.json'} and results.md")


if __name__ == "__main__":
    main()
