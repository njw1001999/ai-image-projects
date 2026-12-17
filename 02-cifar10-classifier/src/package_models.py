"""打包集成模型权重（v2/v3/v4）为 models_ensemble.zip。"""
from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
members = [
    ("outputs_v2/best_model.pth", "models/outputs_v2.pth"),
    ("outputs_v3/best_model.pth", "models/outputs_v3.pth"),
    ("outputs_v4/best_model.pth", "models/outputs_v4.pth"),
]
readme = """CIFAR-10 集成模型权重
=====================
- outputs_v2.pth : WRN-16-4, MixUp/CutMix + 弱类过采样, val 92.10%, holdout 89.81%
- outputs_v3.pth : WRN-16-4, seed 123, val 91.90%, holdout 90.34%
- outputs_v4.pth : WRN-16-8, val 92.90%, holdout 91.26% (TTA 91.64%)

集成方式：三个模型 softmax 概率等权平均（集成留出集 91.48%，TTA 91.58%）。

用法（在项目根目录）：
python src/ensemble_eval.py --ckpts models/outputs_v2.pth models/outputs_v3.pth models/outputs_v4.pth \
    --holdout-npz data/raw/test_holdout.npz --out-dir outputs_ensemble
"""

out = root / "models_ensemble.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for src, arc in members:
        path = root / src
        if not path.exists():
            raise FileNotFoundError(path)
        zf.write(path, arc)
    zf.writestr("models/README.txt", readme)

print(f"完成: {out} ({out.stat().st_size / 1024**2:.1f} MB)")
with zipfile.ZipFile(out) as zf:
    for info in zf.infolist():
        print(f"  {info.filename}  {info.file_size / 1024**2:.1f} MB")