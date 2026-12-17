# CIFAR-10 图像分类系统 — 实验报告

## 一、结论

| 项目 | 结果 |
|---|---|
| 主模型 | ConvNeXt-T（ImageNet 预训练微调） |
| 验证集准确率 | **97.5%**（1000 张错 25 张） |
| 目标 | ≥ 90%，已超额完成 |
| 训练耗时 | 30 epoch，约 41 分钟（RTX 4060 Laptop 8GB） |
| 对照基线 | ResNet50：95.7% |

## 二、数据与任务

- 10 类（airplane / automobile / bird / cat / deer / dog / frog / horse / ship / truck），32×32 RGB。
- 训练：每类 1000 张，共 10,000；验证：每类 100 张，共 1,000。
- 文件名↔标签由 `data/cifar10_subset/labels.csv` 给出，四列：`split,filepath,label,class_name`。
- 数据包按你给的规格从 CIFAR-10 官方包按类抽样构建：训练来自官方 train、验证来自官方 test，两者不重叠（`prepare_data.py`，固定 seed=42 可复现）。

## 三、方法

| 组件 | 设置 |
|---|---|
| 输入 | 32×32 双三次上采样到 224×224 |
| 骨干 | ConvNeXt-T，ImageNet-1K 预训练 |
| 数据增强 | Resize(256)+RandomCrop(224)、水平翻转、ColorJitter、RandAugment(2,5) |
| 正则 | CutMix(α=1, p=0.3)、Label Smoothing 0.1、weight decay 0.05 |
| 优化 | AdamW，lr 1e-4，2 epoch warmup + cosine 退火 30 epoch |
| 其他 | 冻结 BN running 统计量、参数 EMA(0.995)、梯度裁剪 5.0 |
| 推理 | 2 视图 TTA（原图 + 水平翻转） |

选择预训练微调而非从头训练的原因：1 万张训练样本从头训练一个 CNN 通常只能到 70–80%，而 ImageNet 预训练特征可以把起点直接拉到 90% 以上。

## 四、训练曲线解读

![训练曲线对比](outputs/compare_curves.png)

完整逐 epoch 数据在 `outputs_cnt/convnext_tiny/history.json`，单模型曲线在 `outputs_cnt/convnext_tiny/curves.png`。

**1. 0–2 epoch（warmup）：垂直上升段。**
学习率从 0 线性升到 1e-4，训练 loss 从 1.65 跌到 0.87，验证准确率从 91.7% 直接跳到 95.9%。这一段几乎全部收益来自 ImageNet 预训练特征与 10 类的快速对齐，而不是从零学特征。

**2. 3–10 epoch（主提升期）：曲线最陡的部分。**
训练 loss 缓降到 0.65 左右，验证准确率从 96% 爬到 97.5%，在第 10 epoch 达到全程最高（EMA 权重）。这一段模型在学「CIFAR 特有的类间差异」，例如把 cat 和 dog 的特征拉开。

**3. 11–30 epoch（平台期）：曲线走平。**
验证准确率在 96.4%–97.0% 之间小幅震荡，余弦学习率从 1e-4 衰减到 0，loss 稳定在 0.58–0.60 不再下降。说明模型容量在该数据规模下已接近饱和，继续训练只会拟合训练集噪声。

**4. 为什么训练准确率（92–95%）反而低于验证准确率（97.5%）？**
这不是异常。训练侧用了 RandAugment、CutMix、Label Smoothing 等强扰动，训练准确率被刻意压低；验证侧是干净图像、不做增强。训练/验证曲线之间没有出现「训练 99.9%、验证 95%」那种典型过拟合缺口——对比 ResNet50 基线（无 CutMix，训练 99.9%、验证 95.7%，gap 4.2%）可以看得很清楚：**强增强 + CutMix 是泛化更好的关键**。

**5. 损失曲线没有出现 U 形回升。**
验证 loss 从 0.75 单调降到 0.58 后保持平稳，没有反弹，进一步说明训练后期没有过拟合。

## 五、错误分析

![混淆矩阵](outputs_cnt/convnext_tiny/confusion_matrix.png)

- 10 类中 8 类准确率 ≥ 96%，frog 100%、airplane/horse/ship 99%。
- 主要错误集中在 **cat（91%）↔ dog**：9 张错里 6 张判成 dog；以及 **truck（95%）→ automobile**：5 张全部判成 automobile。
- 这两组是 CIFAR-10 的经典歧义对：32×32 下猫狗毛发纹理、卡车与汽车的车头轮廓信息不足，属于数据本身的标注边界问题，不是模型 bug。
- 若要进一步逼近 99%，需要更多数据（完整 5 万训练集）或更强的预训练特征；以 1 万张监督样本计，97.5% 已接近该规模的上限区间。

## 六、复现

```powershell
python prepare_data.py     # 构建数据包（已随包提供，可跳过）
python train.py --model convnext_tiny --epochs 30 --batch-size 64 --lr 1e-4 `
  --freeze-bn --randaugment --cutmix-prob 0.3 --ema-decay 0.995 --out outputs_cnt
python ensemble.py --checkpoints outputs_v2/resnet50/best.pt outputs_cnt/convnext_tiny/best.pt
```

产物：`best.pt`（最佳权重）、`history.json`（逐 epoch 曲线数据）、`metrics.json`（最终指标+混淆矩阵）、`curves.png`、`confusion_matrix.png`。
