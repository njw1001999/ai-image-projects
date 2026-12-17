"""对比图：10k 课程口径（主图）与含 50k 附录的完整对比。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load(path: Path, key: str = "val_acc"):
    if not path.exists():
        return None
    d = json.load(open(path, encoding="utf-8"))
    acc = d.get(key) if d.get(key) is not None else d.get("ensemble_acc")
    return acc, d.get("ci95_low"), d.get("ci95_high")


def draw(entries, path: Path, title: str, ylim=(85, 94.5)) -> None:
    labels, val_acc, val_err, hold_acc, hold_err = [], [], [], [], []
    for name, vp, hp in entries:
        v = load(vp)
        h = load(hp) if hp else None
        if v is None:
            continue
        labels.append(name)
        val_acc.append(v[0] * 100)
        val_err.append((v[0] - v[1]) * 100)
        if h:
            hold_acc.append(h[0] * 100)
            hold_err.append((h[0] - h[1]) * 100)
        else:
            hold_acc.append(np.nan)
            hold_err.append(0)

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    b1 = ax.bar(x - w / 2, val_acc, w, yerr=val_err, capsize=4, label="验证集 1,000（选模，有偏）", color="#4C72B0")
    b2 = ax.bar(x + w / 2, hold_acc, w, yerr=hold_err, capsize=4, label="留出集 9,000（无偏，只评一次）", color="#DD8452")
    ax.axhline(90, color="#C44E52", linestyle="--", linewidth=1, label="目标线 90%")
    ax.set_xticks(x, labels, rotation=12)
    ax.set_ylim(*ylim)
    ax.set_ylabel("准确率 (%)")
    ax.set_title(title)
    for bars, errs in ((b1, val_err), (b2, hold_err)):
        for b, e in zip(bars, errs):
            h = b.get_height()
            if not np.isnan(h):
                ax.text(b.get_x() + b.get_width() / 2, h + e + 0.15, f"{h:.1f}", ha="center", fontsize=8)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"已保存 {path}")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / "outputs_ensemble"
    out.mkdir(exist_ok=True)

    entries = [
        ("v1 基线", root / "outputs" / "v1_summary.json", root / "outputs" / "v1_holdout_summary.json"),
        ("v2 MixUp/CutMix", root / "outputs_v2" / "summary.json", root / "outputs_v2" / "holdout_summary.json"),
        ("v3 seed123", root / "outputs_v3" / "summary.json", root / "outputs_v3" / "holdout_summary.json"),
        ("v4 16-8", root / "outputs_v4" / "summary.json", root / "outputs_v4" / "holdout_summary.json"),
        ("集成", out / "ens_summary.json", out / "ens_holdout_summary.json"),
    ]
    draw(entries, out / "comparison_10k.png", "10k 课程口径：验证集 vs 测试留出集（95% Wilson CI）", ylim=(85, 95))

    entries_all = entries + [
        ("v5 50k（附录）", root / "outputs_v5" / "summary.json", root / "outputs_v5" / "v5_holdoutsummary.json"),
    ]
    draw(entries_all, out / "comparison.png", "全部实验：验证集 vs 测试留出集（v5 仅附录，不混入课程口径）", ylim=(85, 97.5))


if __name__ == "__main__":
    main()