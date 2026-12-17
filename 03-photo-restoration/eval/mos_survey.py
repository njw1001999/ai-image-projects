"""MOS 盲评脚手架：把各消融组出图匿名化、随机排序，生成评分表模板。

真实打分由 15–20 名评审完成（本脚本不采集在线评分）：
1. 把待评结果图按 `<source>_<variant>.png` 命名放进一个目录；
2. 运行 `python eval/mos_survey.py --images <目录> --out eval/mos`；
3. 评审只看 `mos/images/` 里的匿名图，在 `mos/sheet.csv` 填 1–5 分；
4. 回收后用 `mos/manifest.json` 还原 source/variant，统计 MOS 均值与方差。

评分锚点：5=修复自然可信，4=轻微瑕疵，3=可接受，2=明显缺陷，1=不可用。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

RATERS = 18  # 计划 15–20 人，默认 18
SEED = 11


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=str, required=True, help="结果图目录，命名 <source>_<variant>.png")
    ap.add_argument("--out", type=str, default="eval/mos")
    ap.add_argument("--raters", type=int, default=RATERS)
    args = ap.parse_args()

    src_dir = Path(args.images)
    outdir = Path(args.out)
    img_dir = outdir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in src_dir.glob("*.png") if "_" in p.stem)
    manifest = []
    for i, p in enumerate(files):
        source, _, variant = p.stem.rpartition("_")
        anon = f"m{i:03d}"
        shutil.copy(p, img_dir / f"{anon}.png")
        manifest.append({"anon": anon, "source": source, "variant": variant})

    # 匿名化映射本身也要保密：manifest 不随图片分发给评审。
    rng = __import__("numpy").random.default_rng(SEED)
    order = list(range(len(manifest)))
    rng.shuffle(order)

    rows = []
    for rater in range(1, args.raters + 1):
        perm = order.copy()
        rng.shuffle(perm)
        for pos, idx in enumerate(perm):
            rows.append({"rater": rater, "pos": pos + 1, "image_id": manifest[idx]["anon"],
                         "quality": "", "comment": ""})

    with (outdir / "sheet.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["rater", "pos", "image_id", "quality", "comment"])
        w.writeheader()
        w.writerows(rows)

    (outdir / "manifest.json").write_text(json.dumps(
        {"seed": SEED, "raters": args.raters, "items": manifest}, ensure_ascii=False, indent=2), "utf-8")

    print(f"[mos] {len(manifest)} 张匿名图 -> {img_dir}")
    print(f"[mos] 评分表 -> {outdir/'sheet.csv'}（{args.raters} 名评审）")


if __name__ == "__main__":
    main()
