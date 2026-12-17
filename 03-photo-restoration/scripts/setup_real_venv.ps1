# 搭建真实模型隔离环境 .venv-real
# 用法：pwsh scripts/setup_real_venv.ps1
# 注意：basicsr 1.4.2 是 2022 年的 sdist，已在 third_party 里打两处补丁：
#   1) setup.py get_version：locals() 取 __version__ 在 Python 3.13 取不到，改用独立 globals 字典；
#   2) basicsr/data/degradations.py：torchvision 已删除 functional_tensor，改从 functional 导入 rgb_to_grayscale。
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv-real\Scripts\python.exe"

if (-not (Test-Path $py)) {
    python -m venv (Join-Path $root ".venv-real")
}

& $py -m pip install --upgrade pip

# 1) torch / torchvision（CPU 包；GPU 机改用 download.pytorch.org/whl/cu124 对应版本）
& $py -m pip install torch==2.9.1 torchvision==0.24.1

# 2) 后端基础依赖
& $py -m pip install fastapi==0.168.1 "uvicorn[standard]==0.57.0" python-multipart==0.0.34 `
    pydantic==2.14.4 opencv-python-headless==5.1.0.95 pillow==13.0.0 numpy==2.5.5 httpx==0.29.0 pytest==9.2.0

# 3) basicsr 1.4.2（打过补丁的本地 sdist，不开构建隔离）
& $py -m pip install --no-build-isolation --no-deps (Join-Path $root "third_party\basicsr-1.4.2")

# 4) GFPGAN / RealESRGAN / facexlib
& $py -m pip install gfpgan==1.3.8 realesrgan==0.3.0 facexlib==0.3.0

# 5) LaMa（torchscript 模型，纯推理薄封装，--no-deps 保留现代 numpy/opencv）
& $py -m pip install --no-deps simple-lama-inpainting

# 6) DDColor 走 modelscope 及其运行时依赖
& $py -m pip install modelscope==1.40.3 datasets==5.2.0 timm==1.0.32 `
    addict==2.4.0 lmdb==3.0.0 simplejson==4.3.0 sortedcontainers==2.4.0 einops==0.8.2 `
    scikit-image==0.26.0 scipy==1.18.1 PyYAML==6.0.5 tqdm==4.70.1 future yapf

Write-Host "real venv ready: .venv-real"
