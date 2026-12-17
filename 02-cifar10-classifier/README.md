# CIFAR-10 图像分类系统（课程口径 10k）

自建 WideResNet（无预训练）+ 强增强 + MixUp/CutMix + EMA + 早停；含无偏留出集评测、置信区间与噪声判读、错例分析，以及带低置信复核、Grad-CAM 三态、难例回流、缓存与漂移监控的演示页。

> **仓库说明**：本目录已包含完整数据（`data/`）、各版本权重（`outputs*/` 的 `.pth` / `.onnx`）、5 个交付 zip 以及早期迁移学习版本（`legacy-transfer-learning/`）。首次克隆后请先在仓库根目录运行 `python tools/restore_large_files.py` 还原 3 个被拆分的大文件（`data/cifar10_full/cache.npz`、`data/raw/cifar-10-python.tar.gz`、`legacy-transfer-learning/...`），再按下方命令直接运行。

> **口径**：正式交付 = 10,000 张训练 / 1,000 张验证选模 / 9,000 张留出集只评一次。50k 与部署实验在报告附录，不混入本页主指标。

## 结果（课程口径）

| 模型 | 验证集 1,000（选模，有偏） | 留出集 9,000（无偏） |
| --- | --- | --- |
| v1 基线 WRN-16-4 | 91.60%（89.72–93.16） | 89.47%（88.82–90.08） |
| v2 MixUp/CutMix + 过采样 | 92.10%（90.26–93.62） | 89.81%（89.17–90.42） |
| v3 seed 123 | 91.90%（90.04–93.44） | 90.34%（89.72–90.94） |
| v4 WRN-16-8 | 92.90%（91.14–94.33） | 91.26%（90.65–91.82） |
| **集成 v2+v3+v4** | **92.90%** | **91.48%（90.88–92.04）** |

- **v1：91.60% ± 1.72%**（验证集）；EMA、TTA、不同 seed 之间 0.2–0.5 点的差异均落在 CI 内，按噪声处理。
- 指标唯一来源：`results/official.json`（演示页与报告共用）。

## 演示页

```bash
python src/demo_app.py --port 7860     # http://127.0.0.1:7860
```

- 副标题显示真实指标与口径；单模型 v4，集成指标同时标注。
- **低置信复核**：Top-1 < 0.6 时不给类别，提示人工复核并列出候选。
- **Grad-CAM 三态**：叠加 / 热力图 / 原图；显示预处理、前向、Grad-CAM、合计耗时。
- **示例**：6 张正常样本 + 2 张真实错例（cat→dog 77.8%、bird→frog 73.1%）。
- **错例画廊**：Top-12 高置信错例（真值 → 预测 → 置信度）。
- **混淆矩阵与模型卡**：留出集 9,000 张混淆矩阵 + 参数、指标、弱点、适用场景与口径说明。
- **难例回流**：点“预测错了”把图片写入 `hard_examples/images/<md5>.png`，清单写入 `hard_examples/labels.csv` 与 `feedback.jsonl`。
- **MD5 缓存**：同一图像第二次识别命中 `demo_cache/cache.json`，前向/Grad-CAM 记 0 ms。
- **预测日志**：`demo_logs/predictions.jsonl`；监控页展示缓存命中率、低置信占比、P95 延迟与类别漂移表。
- **离线包**：`demo_bundle.zip`（约 44 MB，含 v4 权重、1,000 张验证图、`official.json`、脚本与素材），解压后按 `README_demo.txt` 运行。

## 数据

| 项目 | 说明 |
| --- | --- |
| 类别 | 10 类（airplane … truck） |
| 图片 | 32×32 RGB PNG |
| 训练集 | 每类 1000 张，共 10,000（官方 train 集，种子 42） |
| 验证集 | 每类 100 张，共 1,000（官方 test 集，选模用） |
| 留出集 | 9,000（test 集剩余，900/类） |
| 标签映射 | `labels.csv`（filename, relative_path, label, class_name, split）+ `train.csv` / `val.csv` |

## 目录

```
cifar10-classifier/
├── results/official.json         # 口径与指标唯一来源
├── data/
│   ├── raw/                      # 官方数据 + test_holdout.npz（9000 张）
│   └── cifar10_subset/           # 10k 作业版数据包
├── src/
│   ├── prepare_data.py           # 10k/1k 数据包
│   ├── make_holdout.py           # 9000 张留出集
│   ├── model.py / dataset.py
│   ├── train.py                  # 训练（MixUp/CutMix、过采样、EMA、早停）
│   ├── evaluate.py               # 评估（Wilson CI、混淆矩阵、softmax TTA）
│   ├── ensemble_eval.py          # 集成评估
│   ├── demo_app.py               # 演示页（主入口）
│   ├── demo_figures.py           # 生成 Grad-CAM 案例图
│   ├── demo_gradio.py            # 早期精简版演示（保留）
│   ├── export_onnx.py            # 附录 B：ONNX/INT8
│   ├── distill.py                # 附录 B：蒸馏
│   ├── serve_fastapi.py          # FastAPI 服务
│   ├── tsne_features.py          # t-SNE
│   └── mine_errors.py            # 高置信错例
├── hard_examples/                # 难例回流（运行后生成）
├── demo_logs/                    # 预测日志（运行后生成）
├── demo_cache/                   # MD5 缓存（运行后生成）
├── outputs/ ~ outputs_v4/        # 各版本训练与评估
├── outputs_ensemble/             # 集成结果、comparison_10k.png
├── outputs_demo/                 # 演示页截图、Grad-CAM 案例图
├── demo_bundle.zip               # 演示交付包（离线可跑）
├── outputs_v5/ outputs_kd/ …     # 附录实验（50k / 蒸馏）
├── report.md
└── README.md
```

## 快速开始

```bash
pip install -r requirements.txt

python src/prepare_data.py
python src/make_holdout.py

# v4（最佳单模型）
python src/train.py --depth 16 --widen 8 --epochs 300 --patience 30 --seed 7 --out-dir outputs_v4

# 评估
python src/evaluate.py --ckpt outputs_v4/best_model.pth --out-dir outputs_v4
python src/evaluate.py --ckpt outputs_v4/best_model.pth --out-dir outputs_v4 \
    --holdout-npz data/raw/test_holdout.npz

# 演示
python src/demo_app.py --port 7860
python src/demo_figures.py
```

## 附录实验（冻结，不参与课程口径）

- 50k 全量：留出集 95.51%（95.06–95.92），见报告附录 A。
- ONNX/INT8：11.01 MB → 2.82 MB，95.49%；蒸馏学生 0.69M / 93.30%，见附录 B。
- 正式部署、TensorRT、WRN-28-10、多 seed 集成等，等精度口径定型后再按序推进。