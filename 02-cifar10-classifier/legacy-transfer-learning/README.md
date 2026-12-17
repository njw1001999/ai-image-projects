# CIFAR-10 图像分类系统（PyTorch）

10 类、32×32 彩色小图；训练每类 1000 张（共 10,000）、验证每类 100 张（共 1,000），
文件名与标签的对应关系记录在 `data/cifar10_subset/labels.csv`。

## 目录结构

```
prepare_data.py          从 CIFAR-10 官方包构建训练/验证数据包（每类 1000/100）
train.py                 训练 + 验证 + TTA 评估 + 混淆矩阵 + 曲线
ensemble.py              多模型 TTA 集成评估
data/cifar10_subset/     train/ val/ labels.csv class_names.txt
outputs_v2/resnet50/     ResNet50 基线（best.pt / curves.png / metrics.json）
outputs_cnt/convnext_tiny/ ConvNeXt-T 主模型
```

## 环境

- Python 3.13 / PyTorch 2.9.1+cu126 / torchvision 0.24.1
- GPU：RTX 4060 Laptop 8GB（CPU 也能跑，只是慢）

```powershell
python -m pip install torch torchvision matplotlib
```

## 数据包格式

`labels.csv` 四列：`split,filepath,label,class_name`

```
split,filepath,label,class_name
train,train/airplane/airplane_0000.png,0,airplane
val,val/airplane/airplane_0000.png,0,airplane
```

换成自己的包时，只要保持同样的 CSV 列和目录相对路径，`--data` 指向包根目录即可。

## 训练

```powershell
# 主模型：ConvNeXt-T + ImageNet 预训练 + RandAugment + CutMix + EMA
python train.py --model convnext_tiny --epochs 30 --batch-size 64 --lr 1e-4 `
  --freeze-bn --randaugment --cutmix-prob 0.3 --ema-decay 0.995 --out outputs_cnt

# 基线：ResNet50
python train.py --model resnet50 --epochs 40 --batch-size 64 --lr 1e-4 `
  --freeze-bn --randaugment --ema-decay 0.995 --out outputs_v2
```

训练完成后，`outputs_*/<model>/` 下会生成：

- `best.pt`：验证集最优权重（raw 或 EMA 中较好者）
- `history.json`：逐 epoch 的 train/val loss、acc、EMA acc、学习率
- `metrics.json`：最终 raw / TTA 准确率、每类准确率、混淆矩阵
- `curves.png` / `confusion_matrix.png`

## 集成评估

```powershell
python ensemble.py --checkpoints outputs_v2/resnet50/best.pt outputs_cnt/convnext_tiny/best.pt
```
