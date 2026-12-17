"""打包演示页交付：解压后 python src/demo_app.py 即可运行。"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def add(zf: zipfile.ZipFile, path: Path, arc: str) -> None:
    if path.exists():
        zf.write(path, arc)
    else:
        print(f"跳过（不存在）：{path}")


def main() -> None:
    readme = """CIFAR-10 演示页（课程口径 10k）
================================
解压后在本目录执行：
    pip install -r requirements.txt   # 或手动装 torch torchvision gradio pandas matplotlib
    python src/demo_app.py --port 7860
浏览器打开 http://127.0.0.1:7860

内容
----
src/                演示页与依赖脚本（evaluate/train/model/dataset/demo_gradio）
results/official.json  口径与指标唯一来源（页面副标题、模型卡都读它）
outputs_v4/         v4 WRN-16-8 权重、留出集混淆矩阵、验证集预测明细
data/cifar10_subset/val/  1,000 张验证图（示例与错例画廊用）
assets/             页面截图与三张 Grad-CAM 案例
hard_examples/      运行后生成：难例回流（图片 + labels.csv + feedback.jsonl）
demo_logs/          运行后生成：predictions.jsonl
demo_cache/         运行后生成：MD5 结果缓存

口径：10k 训练 / 1k 验证选模 / 9k 留出集只评一次；v4 留出集 91.26%（90.65–91.82），
集成 91.48%（90.88–92.04）。50k 与部署实验在报告附录，不混入本页指标。
"""
    out = ROOT / "demo_bundle.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README_demo.txt", readme)
        add(zf, ROOT / "requirements.txt", "requirements.txt")
        for name in ("demo_app.py", "demo_gradio.py", "evaluate.py", "train.py", "model.py", "dataset.py"):
            add(zf, ROOT / "src" / name, f"src/{name}")
        add(zf, ROOT / "results" / "official.json", "results/official.json")
        add(zf, ROOT / "outputs_v4" / "best_model.pth", "outputs_v4/best_model.pth")
        add(zf, ROOT / "outputs_v4" / "holdout_confusion_matrix.png", "outputs_v4/holdout_confusion_matrix.png")
        add(zf, ROOT / "outputs_v4" / "predictions.csv", "outputs_v4/predictions.csv")
        for name, arc in (
            ("app_home.png", "assets/app_home.png"),
            ("demo_cat_correct.png", "assets/demo_cat_correct.png"),
            ("demo_cat_error.png", "assets/demo_cat_error.png"),
            ("demo_bird_frog.png", "assets/demo_bird_frog.png"),
        ):
            add(zf, ROOT / "outputs_demo" / name, arc)
        val = ROOT / "data" / "cifar10_subset" / "val"
        for p in val.rglob("*.png"):
            zf.write(p, f"data/cifar10_subset/val/{p.relative_to(val).as_posix()}")
    print(f"demo_bundle.zip {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()