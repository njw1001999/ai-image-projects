# CIFAR-10 图像分类实验报告（课程口径 10k）

## 1. 口径裁决（先定这个，再谈精度）

- **正式交付口径：10,000 张训练 / 1,000 张验证 / 9,000 张留出集。** 这是作业原始要求，也是本报告主表、演示页副标题、模型卡的唯一口径。
- **50,000 张全量实验已完成，但冻结为附录 A。** 不进主表、不进演示副标题，等汇报结束后再决定是否升级口径；继续推进 WRN-28-10、多 seed 集成也排在汇报之后。
- **蒸馏、INT8、TensorRT 是技术验证，冻结为附录 B。** 精度口径未定型前正式部署没有意义，本轮不作为交付指标。
- 页面与报告的数字来自同一份配置：`results/official.json`（演示页启动时读取，副标题、模型卡、混淆矩阵说明均由它生成）。

## 2. 评测协议

| 集合 | 来源 | 数量 | 用途 |
| --- | --- | --- | --- |
| 训练集 | 官方 train 集分层抽样（种子 42） | 10,000（1000/类） | 训练 |
| 验证集 | 官方 test 集分层抽样 | 1,000（100/类） | 选模、调参（有偏，只作开发指标） |
| 测试留出集 | test 集剩余部分（像素 MD5 排除验证集） | 9,000（900/类） | **只评一次，报告最终指标** |

- **最终指标只用这 9,000 张**，它们没有参与任何 checkpoint 选择、超参搜索或集成组合筛选。
- 所有准确率附 **Wilson 95% 置信区间**。1,000 张验证集的 CI 约 **±1.7 点**。
- **v1 基线的正式表述：验证集 91.60% ± 1.72%（95% CI 89.72–93.16）；留出集 89.47%（88.82–90.08）。**
- **噪声判读**：EMA、TTA 与不同 seed 之间 0.2–0.5 点的差异全部落在 CI 内，按噪声处理，不写成“提升”。

| 对比 | 差值 | 对应 95% CI 半宽 | 判定 |
| --- | --- | --- | --- |
| v1 raw 91.60 vs TTA 91.20 | 0.40 | 1.72 | 噪声 |
| v2 89.81 vs v3 90.34（不同 seed） | 0.53 | ≈0.6 | 噪声 |
| v4 91.26 vs 集成 91.48 | 0.22 | ≈0.6 | 噪声 |
| v4 TTA 91.64 vs 91.26 | 0.38 | 0.58 | 噪声 |

**EMA 与 TTA 核查**：

- v4 的 EMA decay 为 **0.998**（300 轮训练，落在建议的 0.995–0.999 区间，未使用 0.9999）。选模时同时评估 raw 与 EMA，最终保存的是 **raw 权重**（`checkpoint_source=raw`，epoch 285），EMA 没有更好，差值与 1k 验证集的 ±1.7 点噪声一致。
- TTA 在 `src/evaluate.py` 中实现为“原图与水平翻转图分别 softmax，再对概率求平均”，不是对 argmax 投票；且 TTA 用的就是保存的 `best_model.pth`，不存在另一套权重。
- v4 的 TTA 从 91.26% 到 91.64%（+0.38），方向合理但幅度在 CI 内：训练已用水平翻转，模型对翻转本就鲁棒，TTA 只能带来小幅方差削减。v1 验证集 TTA 91.20% 低于 raw 91.60%，同样是 1k 验证集的采样噪声，不是实现 bug。

## 3. 数据包

- 训练 10,000 张（1000/类）、验证 1,000 张（100/类），32×32 RGB PNG，类别均衡。
- `labels.csv`：`filename, relative_path, label(0–9), class_name, split`，另附 `train.csv` / `val.csv`。
- 50k 数据包（`data/cifar10_full`）只在附录 A 使用，不进入本节口径。

![数据样例](outputs/dataset_preview.png)

## 4. 模型与训练

- 骨干：自建 WideResNet（预激活残差块），无预训练。v1–v3 用 WRN-16-4（2.75M），v4 用 WRN-16-8（10.96M）。
- 增强：RandomCrop(32, padding=4) + 水平翻转 + RandAugment(1,7) + MixUp(α=0.2)/CutMix(α=1.0)（p=0.5）。
- 优化：SGD momentum 0.9 + nesterov，lr 0.15，5 epoch warmup + cosine，batch 256，label smoothing 0.1，AMP，EMA decay 0.998。
- 弱类过采样：bird、cat 各 1.3×；早停 patience=30（min 150，v4 的 best 在 285 轮，未触发）。
- 选模规则：同时评估原始权重与 EMA，取验证集更优者保存；留出集不参与。

## 5. 结果（课程口径）

| 模型 | 参数量 | 验证集 1,000（选模，有偏） | 留出集 9,000（无偏） | 留出集 + TTA |
| --- | --- | --- | --- | --- |
| v1 基线 WRN-16-4 | 2.75M | 91.60%（89.72–93.16） | 89.47%（88.82–90.08） | 91.20% |
| v2 MixUp/CutMix + 过采样 | 2.75M | 92.10%（90.26–93.62） | 89.81%（89.17–90.42） | 90.04% |
| v3 同配方 seed 123 | 2.75M | 91.90%（90.04–93.44） | 90.34%（89.72–90.94） | 90.73% |
| v4 WRN-16-8 | 10.96M | 92.90%（91.14–94.33） | 91.26%（90.65–91.82） | 91.64%（91.05–92.20） |
| **集成 v2+v3+v4（最佳系统）** | 16.5M | **92.90%**（91.14–94.33） | **91.48%**（90.88–92.04） | 91.58% |

![10k 对比图](outputs_ensemble/comparison_10k.png)

**怎么读这张表**：

- 初版 91.60% 是验证集数字，留出集只有 89.47%，两者差 2.1 点正是“用验证集选模”的偏差，报告里必须同时给出，不能只报 91.6。
- 从 v1 到 v4 的改善主要来自容量（WRN-16-8）和弱类过采样；MixUp/CutMix 单独只有 +0.34，落在噪声内，不夸大。
- 集成把留出集从 91.26 抬到 91.48（+0.22），同样在 CI 内；它的价值是降低方差，而不是“稳定涨点”。
- 91.6% 已经过线（≥90%），因此 50k、WRN-28-10、多 seed 集成都停在“待汇报后按序推进”，不在本轮继续。

### 5.1 逐类（集成，留出集 900/类）

| 类别 | 准确率 | 类别 | 准确率 |
| --- | --- | --- | --- |
| airplane | 91.9 | frog | 95.2 |
| automobile | 97.2 | horse | 93.8 |
| bird | 88.2 | ship | 95.9 |
| cat | 82.6 | truck | 93.0 |
| deer | 91.6 | dog | 85.4 |

### 5.2 混淆矩阵（集成，留出集 9,000）

![留出集混淆矩阵](outputs_ensemble/ens_holdout_confusion_matrix.png)

残余错误集中在 cat↔dog（65/73 张）、truck→automobile（36 张）、airplane→ship（24 张）、bird→deer（28 张）。32×32 下这些类的形状/纹理高度重叠，单靠增强已接近上限。

## 6. 错例与标注噪声

v4 在验证集错 71/1000（7.1%），置信度 ≥0.90 的错例 7 张、≥0.80 的 20 张。人工看 Top-20，约 4–6 张疑似错标（飞机标 ship、猫标 dog、船标 airplane），与 CIFAR-10 约 0.6% 的标注噪声率一致。未修改任何标签，只作为误差分析依据。

![v4 高置信错例](outputs_v4/v4_error_grid.png)

## 7. 演示系统（本轮重做）

**http://127.0.0.1:7860**（`python src/demo_app.py --port 7860`）

![演示页首页](outputs_demo/app_home.png)

页面副标题直接读 `results/official.json`：课程口径 10k / 1k / 9k，最佳系统 91.48%（90.88–92.04），本页单模型 v4 91.26%（90.65–91.82），TTA 91.64%。

功能清单：

- **低置信度复核**：Top-1 < 0.6 时不再硬给类别，改为橙色提示“Top-1 仅 26.5%，不直接判定”，列出候选与次选；≥0.6 才显示绿色预测框。
- **推理计时**：预处理 / 前向 / Grad-CAM / 合计，逐次显示；缓存命中时前向与 Grad-CAM 记为 0 ms。
- **Grad-CAM 三态**：叠加、热力图、原图三档切换，由同一个缓存结果驱动，不重复推理。
- **示例**：6 张正常样本（airplane / automobile / cat / dog / frog / ship）+ 2 张真实错例（cat→dog 77.8%、bird→frog 73.1%），来自 v4 验证集预测明细。
- **错例画廊**：按置信度排序的 Top-12 错例，标注“真值 → 预测（置信度）”。
- **混淆矩阵与模型卡**：留出集混淆矩阵 + 参数、训练数据、验证/留出集指标、已知弱点、适用场景、口径说明。
- **难例回流**：选真实类别（可留空）后点“预测错了”，图片写入 `hard_examples/images/<md5>.png`，记录写入 `hard_examples/feedback.jsonl` 和 `labels.csv`，可直接作为微调集。
- **MD5 结果缓存**：同一图片（像素级 MD5）第二次识别直接命中缓存；缓存持久化在 `demo_cache/cache.json`。
- **预测日志与漂移监控**：每次识别写 `demo_logs/predictions.jsonl`（时间、MD5、Top-5、置信度、延迟、是否缓存、是否低置信）；监控页展示累计量、缓存命中率、低置信占比（整体/最近 50 条）、P95 延迟，以及“近 50 条占比 − 整体占比”的类别漂移表。

三个真实案例（v4）：

![正确：cat](outputs_demo/demo_cat_correct.png)
![错例：cat→dog](outputs_demo/demo_cat_error.png)
![错例：bird→frog](outputs_demo/demo_bird_frog.png)

## 8. 附录 A：50k 全量实验（已完成，冻结）

- WRN-16-4，50,000 张训练，185 轮早停（best 155，EMA），37 分钟；留出集 **95.51%（95.06–95.92）**，TTA 95.80%。
- 相对 10k 集成 +4.03 点，验证了“数据量是天花板”。
- **不进入主表、不进入演示副标题**；等汇报结束再决定是否升级为正式口径，届时再跑 WRN-28-10 / 多 seed 集成。

![50k 训练曲线](outputs_v5/training_curves.png)

## 9. 附录 B：压缩与部署探索（冻结）

- ONNX FP32 11.01 MB → INT8 静态量化 2.82 MB（3.9×），留出集 95.49%（−0.03 点）；CPU 单图 1.64 → 0.72 ms。
- 蒸馏：v5（2.75M）→ WRN-16-2（0.69M，T=4、α=0.3），留出集 93.30%，INT8 后 0.75 MB / 93.12%。
- **这些数字只用于证明链路可跑通，不作为本轮交付指标**；正式部署（含 TensorRT）等精度口径定型后再重启，避免返工。

## 10. 复现

```bash
pip install -r requirements.txt

# 10k 数据包 + 9000 留出集
python src/prepare_data.py
python src/make_holdout.py

# 训练（v4 最佳单模型）
python src/train.py --depth 16 --widen 8 --epochs 300 --patience 30 --seed 7 --out-dir outputs_v4

# 评估：验证集选模 + 留出集只评一次
python src/evaluate.py --ckpt outputs_v4/best_model.pth --out-dir outputs_v4
python src/evaluate.py --ckpt outputs_v4/best_model.pth --out-dir outputs_v4 \
    --holdout-npz data/raw/test_holdout.npz

# 集成（仅作对照）
python src/ensemble_eval.py --ckpts outputs_v2/best_model.pth outputs_v3/best_model.pth outputs_v4/best_model.pth \
    --out-dir outputs_ensemble --prefix ens_holdout_ --holdout-npz data/raw/test_holdout.npz

# 演示页
python src/demo_app.py --port 7860
```

## 11. 交付物

| 文件 | 说明 |
| --- | --- |
| `results/official.json` | 口径与指标的唯一来源（页面/报告共用） |
| `src/demo_app.py` | 演示页（识别、低置信复核、三态 Grad-CAM、画廊、混淆矩阵、模型卡、回流、缓存、日志） |
| `src/demo_figures.py` | 生成三张 Grad-CAM 案例图 |
| `hard_examples/` | 难例回流目录（图片 + labels.csv + feedback.jsonl） |
| `demo_logs/predictions.jsonl` | 预测日志（漂移监控数据源） |
| `demo_cache/cache.json` | MD5 结果缓存 |
| `outputs_v4/` | v4 权重、验证/留出集评估、错例网格 |
| `outputs_ensemble/` | 集成评估、`comparison_10k.png`（主图）、`comparison.png`（含 50k 附录） |
| `outputs_demo/` | 演示页首页截图与三张 Grad-CAM 案例图 |
| `demo_bundle.zip` | 演示交付包（v4 权重 + 1,000 张验证图 + `official.json` + 脚本 + 素材） |
| `cifar10_subset.zip` / `models_ensemble.zip` | 10k 数据包与集成权重 |
| `report.md` / `README.md` | 本报告与使用说明 |