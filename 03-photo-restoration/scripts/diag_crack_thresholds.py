"""裂纹候选分支：扩充正样本集 + 阈值敏感性扫描。

背景：SYM_POINT=0.50 / PASS_MIN=0.55 / SYM_MED=0.72 是在 higginson 单张正样本上调出来的，
11 张负样本零误检只说明特异性、不能说明召回。本脚本：

1. 正样本 = 原有 6 张带裂纹/破损底片 + 新增 10 张带裂纹玻璃底片（来源见
   data/demo/crack_pos/SOURCES.md，SLV Broken glass 系列 + Royal Collection Trust）。
2. 负样本 = 原 11 张无裂纹照片（Vilma/Hessling/t1/c1..c6/old/old_1024）。
3. 基线用默认阈值（0.50 / 0.55 / 0.72 / 0.15 / 2.5）逐张报告候选数、最高分候选特征。
4. 单变量扫描 sym_point / min_pass / min_sym / min_run：每个取值报告
   - 正样本自动命中率（>=1 候选 / 正样本数；是召回的上界，不判别候选是否压在真裂纹上）
   - 负样本误报图像率（>=1 候选 / 负样本数）
   - 负样本被标像素占比 max / mean（误检率口径，阈值 0.5%）
5. 输出 eval/results/crack/thresholds/{baseline.json, baseline.txt, sweep_*.csv,
   summary.md, threshold_sensitivity.png}。

为控制扫描耗时，所有图片统一按长边缩到 480px（阈值中 span/rms 是像素尺度，其余比例阈值
不受缩放影响；此口径在 summary.md 里写明）。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.cracks import (PASS_MIN, RUN_MIN, SYM_MED, SYM_POINT, detect_cracks)  # noqa: E402
from app.lab import imread_rgb  # noqa: E402

MAX_SIDE = 480
OUT = ROOT / "eval/results/crack/thresholds"

OLD_POS = [
    ROOT / "demo_higginson/before.png",
    ROOT / "data/demo/crack/crack_school.jpg",
    ROOT / "data/demo/crack/crack_lindt.jpg",
    ROOT / "data/demo/crack/crack_paphian.jpg",
    ROOT / "data/demo/crack/crack_plate.jpg",
    ROOT / "data/demo/crack/crack_acsinte.jpg",
]
NEW_POS = [ROOT / "data/demo/crack_pos" / n for n in (
    "slv_cr001027.jpg", "slv_cr004188.jpg", "slv_cr004221.jpg", "slv_cr004230.jpg",
    "slv_cr004249.jpg", "slv_cr004259.jpg", "slv_cr004266.jpg", "slv_cr004271.jpg",
    "slv_cr004272.jpg", "rct_bibelots_crack.jpg",
)]
NEG = ([ROOT / "data/demo/web/vilma.jpg", ROOT / "data/demo/web/hessling.jpg",
        ROOT / "data/demo/web/t1.jpg"]
       + sorted((ROOT / "data/demo/ref_color").glob("c[0-9].jpg"))
       + [p for p in (ROOT / "data/demo/old.png", ROOT / "data/demo/old_1024.png") if p.exists()])


def load(path: Path) -> np.ndarray:
    rgb = imread_rgb(path)
    h, w = rgb.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        rgb = cv2.resize(rgb, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                         interpolation=cv2.INTER_AREA)
    return rgb


def evaluate(images: dict[str, np.ndarray], names_pos: list[str], names_neg: list[str], **kw) -> dict:
    pos_hit = pos_cands = 0
    neg_hit = 0
    neg_pix = []
    for name in names_pos:
        out = detect_cracks(images[name], **kw)
        if out["n"] > 0:
            pos_hit += 1
        pos_cands += out["n"]
    for name in names_neg:
        out = detect_cracks(images[name], **kw)
        r = float((out["mask"] > 0).mean())
        neg_pix.append(r)
        if out["n"] > 0:
            neg_hit += 1
    return {
        "pos_hit": pos_hit, "pos_total": len(names_pos),
        "pos_hit_rate": round(pos_hit / max(len(names_pos), 1), 3),
        "pos_cands": pos_cands,
        "neg_fp_img": neg_hit, "neg_total": len(names_neg),
        "neg_fp_img_rate": round(neg_hit / max(len(names_neg), 1), 3),
        "neg_fp_pix_max_pct": round(max(neg_pix) * 100, 3),
        "neg_fp_pix_mean_pct": round(float(np.mean(neg_pix)) * 100, 3),
        "over_0.5pct": bool(max(neg_pix) > 0.005),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    images: dict[str, np.ndarray] = {}
    pos_old = [p.stem for p in OLD_POS if p.exists()]
    pos_new = [p.stem for p in NEW_POS if p.exists()]
    neg = [p.stem for p in NEG if p.exists()]
    for p in OLD_POS + NEW_POS + NEG:
        if p.exists():
            images[p.stem] = load(p)
    names_pos = pos_old + pos_new

    # ---------- 基线 ----------
    base_rows = []
    for group, names in (("pos_old", pos_old), ("pos_new", pos_new), ("neg", neg)):
        for name in names:
            out = detect_cracks(images[name])
            cands = out["candidates"]
            best = max(cands, key=lambda c: c["pass_ratio"]) if cands else None
            row = {"name": name, "group": group, "n": out["n"],
                   "mask_ratio_pct": round(float((out["mask"] > 0).mean()) * 100, 3),
                   "best": ({k: best[k] for k in ("span", "span_ratio", "straight_rms",
                                                   "pass_ratio", "run_ratio", "sym", "contrast",
                                                   "sat", "points")} if best else None)}
            base_rows.append(row)
            print(f"[base] {group:<7} {name:<22} n={out['n']} "
                  f"ratio={row['mask_ratio_pct']:.2f}% "
                  + (f"best pass={best['pass_ratio']:.2f} sym={best['sym']:.2f} "
                     f"run={best['run_ratio']:.2f} span={best['span']:.0f}px" if best else ""))
    base = evaluate(images, names_pos, neg)
    print("[base] overall:", base)
    (OUT / "baseline.json").write_text(json.dumps(
        {"config": {"max_side": MAX_SIDE, "sym_point": SYM_POINT, "min_pass": PASS_MIN,
                    "min_sym": SYM_MED, "min_run": RUN_MIN},
         "overall": base, "rows": base_rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"max_side={MAX_SIDE}  sym_point={SYM_POINT} min_pass={PASS_MIN} "
             f"min_sym={SYM_MED} min_run={RUN_MIN}"]
    for r in base_rows:
        b = r["best"]
        lines.append(f"{r['group']:<7} {r['name']:<22} n={r['n']} ratio={r['mask_ratio_pct']:.2f}%"
                     + (f"  best: span={b['span']:.0f} ({b['span_ratio']:.2f}) rms={b['straight_rms']:.2f} "
                        f"pass={b['pass_ratio']:.2f} run={b['run_ratio']:.2f} sym={b['sym']:.2f}"
                        if b else ""))
    (OUT / "baseline.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------- 单变量扫描 ----------
    sweeps = [
        ("sym_point", "sym_point", [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70], SYM_POINT),
        ("pass_min", "min_pass", [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70], PASS_MIN),
        ("min_sym", "min_sym", [0.50, 0.55, 0.60, 0.65, 0.70, 0.72, 0.75, 0.80, 0.85], SYM_MED),
        ("min_run", "min_run", [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35], RUN_MIN),
    ]
    sweep_results: dict[str, list[dict]] = {}
    for label, kwarg, values, default in sweeps:
        rows = []
        print(f"== sweep {label} ==")
        for v in values:
            kw = {} if abs(v - default) < 1e-9 else {kwarg: v}
            res = evaluate(images, names_pos, neg, **kw)
            res["value"] = v
            rows.append(res)
            print(f"  {label}={v:.2f}  pos_hit={res['pos_hit']}/{res['pos_total']} "
                  f"({res['pos_hit_rate']:.2f}) cands={res['pos_cands']} "
                  f"neg_img_fp={res['neg_fp_img']}/{res['neg_total']} "
                  f"neg_pix_max={res['neg_fp_pix_max_pct']:.3f}%")
        sweep_results[label] = rows
        with open(OUT / f"sweep_{label}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["value", "pos_hit", "pos_total", "pos_hit_rate",
                                              "pos_cands", "neg_fp_img", "neg_total",
                                              "neg_fp_img_rate", "neg_fp_pix_max_pct",
                                              "neg_fp_pix_mean_pct", "over_0.5pct"])
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in w.fieldnames})

    # ---------- 曲线图 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
        for ax, (label, kwarg, values, default) in zip(axes.ravel(), sweeps):
            rows = sweep_results[label]
            xs = [r["value"] for r in rows]
            ax.plot(xs, [r["pos_hit_rate"] for r in rows], "o-", color="#1f77b4",
                    label="pos image hit rate (>=1 cand; recall upper bound)")
            ax.plot(xs, [r["neg_fp_img_rate"] for r in rows], "s--", color="#d62728",
                    label="neg image false-alarm rate")
            ax.axvline(default, color="#888888", lw=1, ls=":")
            ax.set_xlabel(label)
            ax.set_ylim(-0.02, 1.02)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7, loc="best")
            ax2 = ax.twinx()
            ax2.plot(xs, [r["neg_fp_pix_max_pct"] for r in rows], "^:", color="#2ca02c",
                     label="neg max candidate pixel %")
            ax2.set_ylabel("neg_fp_pix_max (%)", fontsize=8, color="#2ca02c")
            ax2.tick_params(axis="y", labelcolor="#2ca02c", labelsize=7)
            ax.set_title(f"{label} (default {default})", fontsize=10)
        fig.suptitle(f"Crack candidate threshold sensitivity (max_side={MAX_SIDE}, 16 pos / {len(neg)} neg)",
                     fontsize=12)
        fig.tight_layout()
        fig.savefig(OUT / "threshold_sensitivity.png", dpi=130)
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        print("plot skipped:", exc)

    # ---------- summary.md ----------
    md = ["# 裂纹候选阈值敏感性", "",
          f"- 图像统一缩到长边 {MAX_SIDE}px 扫描；正样本 {len(pos_old)} 张旧 + {len(pos_new)} 张新（SLV / RCT 带裂纹玻璃底片）= {len(names_pos)} 张，负样本 {len(neg)} 张。",
          "- `pos_hit` = 至少产出 1 条候选的正样本数（**recall 上界**：不判断候选是否压在真裂纹上；人工目检见 results.md）。",
          "- `neg_fp_img` = 误报图像数；`neg_fp_pix_max` = 负样本上被标为候选的像素占比最大值（误检率口径，>0.5% 则按约定只提示不自动修）。", "",
          "## 基线（默认阈值）", "",
          f"sym_point={SYM_POINT} · pass_min={PASS_MIN} · min_sym={SYM_MED} · min_run={RUN_MIN}", "",
          f"- 正样本自动命中 {base['pos_hit']}/{base['pos_total']}（{base['pos_hit_rate']:.2f}），候选总数 {base['pos_cands']}",
          f"- 负样本误报图像 {base['neg_fp_img']}/{base['neg_total']}（{base['neg_fp_img_rate']:.2f}），误检像素占比 max {base['neg_fp_pix_max_pct']:.3f}% / mean {base['neg_fp_pix_mean_pct']:.3f}%", "",
          "## 单变量扫描", ""]
    for label, kwarg, values, default in sweeps:
        md += [f"### {label}（默认 {default}）", "",
               "| 值 | 正样本命中 | 命中率 | 候选数 | 负样本误报图 | 负样本误检像素 max% | >0.5% |",
               "|---|---|---|---|---|---|---|"]
        for r in sweep_results[label]:
            mark = " **(默认)**" if abs(r["value"] - default) < 1e-9 else ""
            md.append(f"| {r['value']:.2f}{mark} | {r['pos_hit']}/{r['pos_total']} | {r['pos_hit_rate']:.2f} | "
                      f"{r['pos_cands']} | {r['neg_fp_img']}/{r['neg_total']} | "
                      f"{r['neg_fp_pix_max_pct']:.3f} | {r['over_0.5pct']} |")
        md.append("")
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()