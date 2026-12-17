"""打包交付物：模型权重、部署产物、演示素材。"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def add(zf: zipfile.ZipFile, path: Path, arc: str) -> None:
    if path.exists():
        zf.write(path, arc)
    else:
        print(f"跳过（不存在）：{path}")


def main() -> None:
    # 1) 部署包
    deploy_readme = """CIFAR-10 部署包（v5 WRN-16-4, 50k 全量训练）
================================================
onnx/cifar10_wrn_fp32.onnx   FP32 ONNX（11.01 MB，动态 batch）
onnx/cifar10_wrn_int8.onnx   INT8 静态量化（2.82 MB，QDQ，500 张校准）
outputs/deploy_summary.json  体积/精度/延迟基准（FP32 vs INT8 vs PyTorch GPU）
scripts/export_onnx.py       重新导出与量化
scripts/serve_fastapi.py     FastAPI 服务（/predict、/predict_batch、/health）
scripts/demo_gradio.py       Gradio 演示（上传 → Top-5 + Grad-CAM）
images/                      Grad-CAM 示例与 t-SNE 图

快速启动
--------
pip install onnxruntime fastapi uvicorn python-multipart gradio
uvicorn scripts.serve_fastapi:app --host 127.0.0.1 --port 8000
python scripts/demo_gradio.py --ckpt models/best_model.pth

精度（9000 张无偏留出集）
------------------------
FP32 95.52% | INT8 95.49% | CPU 单图 0.72 ms（INT8）
"""
    bundle = ROOT / "deploy_bundle.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README_deploy.txt", deploy_readme)
        add(zf, ROOT / "outputs_deploy" / "cifar10_wrn_fp32.onnx", "onnx/cifar10_wrn_fp32.onnx")
        add(zf, ROOT / "outputs_deploy" / "cifar10_wrn_int8.onnx", "onnx/cifar10_wrn_int8.onnx")
        add(zf, ROOT / "outputs_deploy" / "deploy_summary.json", "outputs/deploy_summary.json")
        add(zf, ROOT / "src" / "export_onnx.py", "scripts/export_onnx.py")
        add(zf, ROOT / "src" / "serve_fastapi.py", "scripts/serve_fastapi.py")
        add(zf, ROOT / "src" / "demo_gradio.py", "scripts/demo_gradio.py")
        add(zf, ROOT / "src" / "evaluate.py", "scripts/evaluate.py")
        add(zf, ROOT / "src" / "model.py", "scripts/model.py")
        add(zf, ROOT / "src" / "train.py", "scripts/train.py")
        add(zf, ROOT / "outputs_v5" / "best_model.pth", "models/best_model.pth")
        add(zf, ROOT / "outputs_demo" / "demo_cat_correct.png", "images/demo_cat_correct.png")
        add(zf, ROOT / "outputs_demo" / "demo_cat_error.png", "images/demo_cat_error.png")
        add(zf, ROOT / "outputs_tsne" / "tsne_val.png", "images/tsne_val.png")
        if (ROOT / "outputs_kd" / "best_model.pth").exists():
            add(zf, ROOT / "outputs_kd" / "best_model.pth", "models/student_wrn16_2_kd.pth")
            add(zf, ROOT / "outputs_kd" / "summary.json", "outputs/kd_summary.json")
            add(zf, ROOT / "outputs_kd" / "kd_holdoutsummary.json", "outputs/kd_holdout_summary.json")
            add(zf, ROOT / "outputs_deploy_kd" / "cifar10_wrn_int8.onnx", "onnx/student_wrn16_2_int8.onnx")
            add(zf, ROOT / "outputs_deploy_kd" / "deploy_summary.json", "outputs/student_deploy_summary.json")
    print(f"deploy_bundle.zip {bundle.stat().st_size / 1e6:.1f} MB")

    # 2) v5 模型包
    model_readme = """CIFAR-10 v5 模型包（WRN-16-4, 50k 全量训练）
==============================================
best_model.pth        EMA 权重，epoch 155，验证集 95.90%
summary.json          验证集 1000 张评估（含 95% CI、逐类）
v5_holdoutsummary.json  留出集 9000 张评估（95.51%，CI 95.06–95.92）
training_curves.png   训练曲线
v5_error_grid.png     高置信错例 Top-20
加载方式：torch.load(..., weights_only=False)，arch 字段为 {"depth":16,"widen":4,"dropout":0.3}
"""
    mp = ROOT / "models_v5.zip"
    with zipfile.ZipFile(mp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.txt", model_readme)
        for name, arc in (
            ("best_model.pth", "best_model.pth"),
            ("summary.json", "summary.json"),
            ("v5_holdoutsummary.json", "v5_holdoutsummary.json"),
            ("training_curves.png", "training_curves.png"),
            ("v5_error_grid.png", "v5_error_grid.png"),
        ):
            add(zf, ROOT / "outputs_v5" / name, arc)
    print(f"models_v5.zip {mp.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()