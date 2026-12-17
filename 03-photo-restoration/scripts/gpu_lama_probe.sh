#!/usr/bin/env bash
# 40% 大面积掩码的 LaMa GPU 复验（AutoDL / Colab，十几分钟跑完）
#
# 背景：CPU 上细划痕 LaMa 已复测健康（PSNR 34.36 / SSIM 0.997，eval/results/lama.json）；
# 唯一没关掉的硬件风险是"掩码很大时 GPU 版 LaMa 是否正常、比 TELEA 好多少"。
#
# 用法：把仓库（含 weights/lama.pt，约 196 MB）上传到实例后，在仓库根目录执行
#   bash scripts/gpu_lama_probe.sh
# 产物：eval/results/lama_gpu_big.json + eval/results/lama_gpu_big.png
set -euo pipefail

# 0) 确认能看见 GPU；没有就停，别用 CPU 数字冒充 GPU
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("no CUDA device: 这一脚本必须在 GPU 实例上跑")
PY

# 1) 只装 LaMa 需要的包（torch 一般实例已带 CUDA 版）
pip install -q simple-lama-inpainting

# 2) 只加载 LaMa 一个 adapter（lama_probe 直接构造 LamaAdapter，不碰另外三个模型）
export PHOTO_REAL=1
export PYTHONPATH=backend

python scripts/lama_probe.py data/demo/web/vilma.jpg --big \
    --out eval/results/lama_gpu_big.json \
    --out-png eval/results/lama_gpu_big.png