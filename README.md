# AI 图像处理项目合集

本仓库完整整理了三个计算机视觉 / 图像处理项目的**源代码、实验数据、模型权重、实验报告、评测结果与效果图**，按项目分为三个目录，每个目录内都有独立的 `README.md` 说明原理、运行方式与目录结构。

## 下载与运行

```bash
git clone https://github.com/njw1001999/ai-image-projects.git
cd ai-image-projects
python tools/restore_large_files.py     # 只需运行一次：合并 7 个被拆分的大文件并校验 SHA-256
```

> GitHub 对单个文件有 100 MiB 上限，因此仓库中 7 个超过上限的数据 / 权重文件以 `.part-aa`、`.part-ab`… 分片保存在原目录（清单见 `large_files_manifest.json`）。克隆后运行一次上面的还原脚本（仅依赖 Python 标准库，Windows / macOS / Linux 通用）即可还原成原文件；加 `--clean` 可在合并成功后删除分片，也可用 `--check` 只检查状态。

三个项目的运行入口：

| 项目 | 直接运行方式 |
| --- | --- |
| 01 黑白照片上色 | 浏览器打开 `01-bw-photo-colorization/index.html`（纯前端、无需后端；「AI 人像 / AI 语义」首次使用时联网加载模型） |
| 02 CIFAR-10 图像分类 | `cd 02-cifar10-classifier && pip install -r requirements.txt && python src/demo_app.py --port 7860`（数据与权重已随仓库提供） |
| 03 老照片智能修复 | `cd 03-photo-restoration && pip install -r requirements.txt`，按 README 第 3 节启动（stub 模式无需 GPU）；真实权重模式见 README 第 4 节（权重已随仓库提供，DDColor 首次运行时自动从 modelscope 下载） |

## 项目总览

| 编号 | 项目 | 目录 | 核心技术 | 代表结果 |
| --- | --- | --- | --- | --- |
| 01 | 黑白照片上色 | [01-bw-photo-colorization](01-bw-photo-colorization/) | 单文件 HTML + Canvas；Levin 优化（多尺度共轭梯度）；AI 人像软分割 + SegFormer-b0 语义断权；参考图迁移 | 纯前端交互上色，按原图分辨率导出 PNG |
| 02 | CIFAR-10 图像分类系统 | [02-cifar10-classifier](02-cifar10-classifier/) | PyTorch；WideResNet + MixUp/CutMix + EMA + 集成；Grad-CAM 三态演示页、低置信复核、难例回流、漂移监控 | 课程口径留出集 9,000 张：最佳集成 **91.48%**（95% CI 90.88–92.04），最佳单模型 v4 91.26%；附录 50k 全量 95.51%；早期迁移学习版验证集 97.5% |
| 03 | 老照片智能修复与彩色化 | [03-photo-restoration](03-photo-restoration/) | LaMa → DDColor → Real-ESRGAN（仅亮度）→ GFPGAN 残差 → LAB 后处理；FastAPI + Vue3 + 状态机；内容寻址缓存；色斑抑制 / 裂纹候选提示 / 语义校验 | 完整前后端 + Docker + 评测与消融脚本 |

## 01 · 黑白照片上色

![黑白照片上色效果](01-bw-photo-colorization/screenshots/效果-风景.png)

单文件前端应用（`01-bw-photo-colorization/index.html`）：在黑白照片上涂几笔，基于 Levin 上色优化沿亮度边缘自动扩散颜色；可选 AI 人像边界（MediaPipe SelfieSegmentation）与 AI 语义区域（SegFormer-b0 ADE20K），支持参考图迁移、色相锁定、细节层、不确定区提示与 A/B 对比。

- 项目说明：[01-bw-photo-colorization/README.md](01-bw-photo-colorization/README.md)
- 直接运行：用 Chrome / Edge 打开 `01-bw-photo-colorization/index.html` 即可，无需安装任何环境
- 效果图：`01-bw-photo-colorization/screenshots/`，以及 `gallery/` 中 1–11 轮“网上试色”迭代对照

## 02 · CIFAR-10 图像分类系统

![10k 口径模型对比](02-cifar10-classifier/outputs_ensemble/comparison_10k.png)

课程口径 **10,000 训练 / 1,000 验证选模 / 9,000 留出集只评一次**。自建 WideResNet（无预训练）+ 强增强 + MixUp/CutMix + EMA 早停，含 Wilson 置信区间、错例与噪声判读、Grad-CAM 演示页、低置信复核、难例回流、MD5 缓存与漂移监控；附录包含 50k 全量、ONNX/INT8、蒸馏实验。

- 项目说明：[02-cifar10-classifier/README.md](02-cifar10-classifier/README.md)
- 实验报告：[02-cifar10-classifier/report.md](02-cifar10-classifier/report.md)
- 指标唯一来源：`02-cifar10-classifier/results/official.json`
- 数据与权重：`data/` 已包含 10k/1k 子集、50k 全量 PNG 与缓存、官方 `cifar-10-python.tar.gz`、`cifar-10-batches-py/`、`test_holdout.npz`；`outputs*/` 已包含各版本 `.pth` / `.onnx` 权重与结果图；根目录还附 5 个交付 zip（`cifar10_subset.zip`、`demo_bundle.zip`、`deploy_bundle.zip`、`models_ensemble.zip`、`models_v5.zip`）
- 演示页：`python src/demo_app.py --port 7860`
- 复现训练：`python src/train.py --depth 16 --widen 8 --epochs 300 --patience 30 --seed 7 --out-dir outputs_v4`（更多命令见 `report.md` 第 10 节）
- 早期版本：[02-cifar10-classifier/legacy-transfer-learning/](02-cifar10-classifier/legacy-transfer-learning/)（ImageNet 预训练微调：ConvNeXt-T 验证集 97.5%，ResNet50 基线 95.7%；代码、报告、数据与权重均已包含）

## 03 · 老照片智能修复与彩色化

![老照片修复前后对比](03-photo-restoration/screenshots/demo_web/compare3.png)

分阶段流水线 **LaMa 缺陷修复 → DDColor 语义上色 → Real-ESRGAN 仅超分亮度 → GFPGAN 人脸结构残差 → LAB 后处理**；Vue3 前端（对比滑块 / 画笔掩码 / 点选上色）+ FastAPI 后端 + PostgreSQL / SQLite 状态机；内容寻址缓存、颜色置信度与色斑抑制、裂纹候选提示层、自动裁边、语义颜色校验；含评测 / 消融脚本与 52 项测试。

- 项目说明：[03-photo-restoration/README.md](03-photo-restoration/README.md)（原理、API、消融口径与已知限制，共 10 节）
- 评测记录：`03-photo-restoration/eval/results/results.md`、`eval/results/synthetic_natural/`
- 效果图索引：见项目 README 第 10 节，或浏览 `03-photo-restoration/screenshots/`；根目录 `demo*/` 保留了全部过程效果图
- 真实权重：`weights/`（GFPGANv1.4、lama、RealESRGAN_x4plus）与 `gfpgan/weights/`（人脸检测 / 解析）已随仓库提供（大文件为分片，先运行还原脚本）
- 快速开始（stub 模式无需 GPU）：`pip install -r requirements.txt` → `PYTHONPATH=backend uvicorn app.main:app --port 8000` → `cd frontend && npm install && npm run dev`
- 真实权重模式：`pwsh scripts/setup_real_venv.ps1` 创建 `.venv-real` 后用 `.venv-real` 的 Python 并设 `PHOTO_REAL=1` 运行 worker（见 README 第 4 节；DDColor 权重约 870 MB，首次运行时 modelscope 自动下载）

## 仓库内容说明

**已包含**

- `01-bw-photo-colorization/`：单文件应用 `index.html`、效果截图、`gallery/` 48 张网上试色对照图
- `02-cifar10-classifier/`：完整源码、报告、`results/official.json`；`data/`（`cifar10_subset/`、`cifar10_full/` 50,000 张训练 PNG + `cache.npz`、`raw/` 官方数据包与 `test_holdout.npz`）；`outputs*/` 全部指标、图表与 `.pth` / `.onnx` 权重；5 个交付 zip；`legacy-transfer-learning/` 早期版本全套（含数据与权重）
- `03-photo-restoration/`：后端 / 前端 / 评测 / 测试 / Docker / `third_party` 全部代码，`weights/` 与 `gfpgan/weights/` 真实权重，`data/demo/` 测试样例图，`eval/results/` 完整评测输出与诊断图，`demo*/` 全部过程效果图，`_src/` 本地 wheel 源
- `tools/restore_large_files.py` 与 `large_files_manifest.json`：大文件还原脚本与 SHA-256 校验清单

**未包含（体积大且与平台相关，可按 README 重建或由程序自动生成）**

- `03-photo-restoration/.venv-real/`（约 1.2 GB 的 Windows 虚拟环境）：用 `pwsh scripts/setup_real_venv.ps1` 重建
- `03-photo-restoration/frontend/node_modules/`：`npm install` 重建（`frontend/dist` 构建产物已包含）
- `03-photo-restoration/data/artifacts/` 与 `data/app.db*`（约 2 GB 运行期内容寻址缓存与任务库）：程序启动后自动创建
- DDColor 上色权重（约 870 MB）：由 modelscope 首次运行时自动下载到 `~/.cache/modelscope`
- 运行日志 `*.log`、`.pytest_cache`、`__pycache__`

## 仓库结构

```
ai-image-projects/
├── README.md
├── large_files_manifest.json     # 7 个拆分大文件的路径 / 大小 / SHA-256 / 分片清单
├── tools/
│   └── restore_large_files.py    # 克隆后运行一次：合并分片并校验
├── 01-bw-photo-colorization/
│   ├── README.md
│   ├── index.html                # 单文件上色应用
│   ├── screenshots/              # 效果截图
│   └── gallery/                  # 网上试色迭代对照图
├── 02-cifar10-classifier/
│   ├── README.md / report.md / requirements.txt
│   ├── results/official.json
│   ├── src/                      # 训练、评估、演示、导出等 25 个脚本
│   ├── data/                     # 课程口径 10k/1k 子集、50k 全量、raw 官方数据与留出集
│   ├── outputs*/                 # 各版本权重、指标、混淆矩阵、曲线、错例、演示截图
│   ├── *.zip                     # 5 个交付包（数据包 / 演示包 / 部署包 / 权重包）
│   └── legacy-transfer-learning/ # 早期迁移学习版本（代码、报告、数据、权重、结果图）
└── 03-photo-restoration/
    ├── README.md / requirements*.txt / docker-compose.yml
    ├── backend/app/              # 流水线、adapter、缓存、状态机、API
    ├── frontend/                 # Vue3 + Vite（含 dist 构建产物）
    ├── weights/  gfpgan/weights/ # 真实权重（大文件为 .part-* 分片）
    ├── data/demo/                # 测试样例图（裂纹正样本、参考彩照等）
    ├── demo*/                    # 过程效果图（真实权重 / web / 裂纹 / 裁边）
    ├── eval/                     # 评测脚本与完整结果
    ├── scripts/ tests/ docker/ third_party/ models/ _src/
    └── screenshots/              # 精选效果图（按原 demo 目录分组）
```