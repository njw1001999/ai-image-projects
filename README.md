# AI 图像处理项目合集

本仓库整理了三个计算机视觉 / 图像处理项目的**源代码、实验报告、评测结果与效果图**，按项目分为三个目录，每个目录内都有独立的 `README.md` 说明原理、运行方式与目录结构。

| 编号 | 项目 | 目录 | 核心技术 | 代表结果 |
| --- | --- | --- | --- | --- |
| 01 | 黑白照片上色 | [01-bw-photo-colorization](01-bw-photo-colorization/) | 单文件 HTML + Canvas；Levin 优化（多尺度共轭梯度）；AI 人像软分割 + SegFormer-b0 语义断权；参考图迁移 | 纯前端交互上色，按原图分辨率导出 PNG |
| 02 | CIFAR-10 图像分类系统 | [02-cifar10-classifier](02-cifar10-classifier/) | PyTorch；WideResNet + MixUp/CutMix + EMA + 集成；Grad-CAM 三态演示页、低置信复核、难例回流、漂移监控 | 课程口径留出集 9,000 张：最佳集成 **91.48%**（95% CI 90.88–92.04），最佳单模型 v4 91.26%；附录 50k 全量 95.51%；早期迁移学习版验证集 97.5% |
| 03 | 老照片智能修复与彩色化 | [03-photo-restoration](03-photo-restoration/) | LaMa → DDColor → Real-ESRGAN（仅亮度）→ GFPGAN 残差 → LAB 后处理；FastAPI + Vue3 + 状态机；内容寻址缓存；色斑抑制 / 裂纹候选提示 / 语义校验 | 完整前后端 + Docker + 评测与消融脚本 |

> **体积说明**：为控制仓库体积，未纳入数据集、大型模型权重（`.pth` / `.pt` / 量化 `.onnx` 等）、Python 虚拟环境（`.venv-real`）、`node_modules` 与打包 zip；各项目的 `README.md` 与 `report.md` 中写明了数据获取、权重来源与完整复现命令。

## 01 · 黑白照片上色

![黑白照片上色效果](01-bw-photo-colorization/screenshots/效果-风景.png)

单文件前端应用（`01-bw-photo-colorization/index.html`）：在黑白照片上涂几笔，基于 Levin 上色优化沿亮度边缘自动扩散颜色；可选 AI 人像边界（MediaPipe SelfieSegmentation）与 AI 语义区域（SegFormer-b0 ADE20K），支持参考图迁移、色相锁定、细节层、不确定区提示与 A/B 对比。

- 项目说明：[01-bw-photo-colorization/README.md](01-bw-photo-colorization/README.md)
- 直接运行：用 Chrome / Edge 打开 `01-bw-photo-colorization/index.html`
- 效果图：`01-bw-photo-colorization/screenshots/`，以及 `gallery/` 中 1–11 轮“网上试色”迭代对照

## 02 · CIFAR-10 图像分类系统

![10k 口径模型对比](02-cifar10-classifier/outputs_ensemble/comparison_10k.png)

课程口径 **10,000 训练 / 1,000 验证选模 / 9,000 留出集只评一次**。自建 WideResNet（无预训练）+ 强增强 + MixUp/CutMix + EMA 早停，含 Wilson 置信区间、错例与噪声判读、Grad-CAM 演示页、低置信复核、难例回流、MD5 缓存与漂移监控；附录包含 50k 全量、ONNX/INT8、蒸馏实验。

- 项目说明：[02-cifar10-classifier/README.md](02-cifar10-classifier/README.md)
- 实验报告：[02-cifar10-classifier/report.md](02-cifar10-classifier/report.md)
- 指标唯一来源：`02-cifar10-classifier/results/official.json`
- 演示页：`python src/demo_app.py --port 7860`
- 早期版本：[02-cifar10-classifier/legacy-transfer-learning/](02-cifar10-classifier/legacy-transfer-learning/)（ImageNet 预训练微调：ConvNeXt-T 验证集 97.5%，ResNet50 基线 95.7%）

## 03 · 老照片智能修复与彩色化

![老照片修复前后对比](03-photo-restoration/screenshots/demo_web/compare3.png)

分阶段流水线 **LaMa 缺陷修复 → DDColor 语义上色 → Real-ESRGAN 仅超分亮度 → GFPGAN 人脸结构残差 → LAB 后处理**；Vue3 前端（对比滑块 / 画笔掩码 / 点选上色）+ FastAPI 后端 + PostgreSQL / SQLite 状态机；内容寻址缓存、颜色置信度与色斑抑制、裂纹候选提示层、自动裁边、语义颜色校验；含评测 / 消融脚本与 52 项测试。

- 项目说明：[03-photo-restoration/README.md](03-photo-restoration/README.md)（原理、API、消融口径与已知限制，共 10 节）
- 评测记录：`03-photo-restoration/eval/results/results.md`、`eval/results/synthetic_natural/`
- 效果图索引：见项目 README 第 10 节，或浏览 `03-photo-restoration/screenshots/`
- 快速开始（stub 模式无需 GPU）：`pip install -r requirements.txt` → `PYTHONPATH=backend uvicorn app.main:app --port 8000` → `cd frontend && npm install && npm run dev`

## 仓库结构

```
ai-image-projects/
├── README.md
├── 01-bw-photo-colorization/
│   ├── README.md
│   ├── index.html                # 单文件上色应用
│   ├── screenshots/              # 效果截图
│   └── gallery/                  # 网上试色迭代对照图
├── 02-cifar10-classifier/
│   ├── README.md / report.md / requirements.txt
│   ├── results/official.json
│   ├── src/                      # 训练、评估、演示、导出等 25 个脚本
│   ├── outputs*/                 # 各版本指标、混淆矩阵、曲线、错例、演示截图
│   └── legacy-transfer-learning/ # 早期迁移学习版本（代码、报告、结果图）
└── 03-photo-restoration/
    ├── README.md / requirements*.txt / docker-compose.yml
    ├── backend/app/              # 流水线、adapter、缓存、状态机、API
    ├── frontend/                 # Vue3 + Vite（不含 node_modules）
    ├── scripts/ tests/ docker/ third_party/ models/
    ├── eval/                     # 评测脚本与结果摘要
    └── screenshots/              # 精选效果图（按原 demo 目录分组）
```