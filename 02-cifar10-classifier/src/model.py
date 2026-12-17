"""自建 CNN：WideResNet-16-4（CIFAR 专用，适合小数据集）。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """预激活残差块：BN-ReLU-Conv3x3-BN-ReLU-Dropout-Conv3x3 (+ shortcut)。"""

    def __init__(self, in_planes: int, out_planes: int, stride: int, dropout: float = 0.3):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.dropout = dropout
        self.equal = in_planes == out_planes and stride == 1
        if not self.equal:
            self.shortcut = nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(x), inplace=True)
        y = self.conv1(out)
        y = F.relu(self.bn2(y), inplace=True)
        if self.dropout > 0:
            y = F.dropout(y, p=self.dropout, training=self.training)
        y = self.conv2(y)
        sc = x if self.equal else self.shortcut(out)
        return y + sc


class WideResNet(nn.Module):
    """WideResNet（Zagoruyko & Komodakis, 2016），CIFAR 版本。

    Args:
        depth: 总层数（16 表示 3 组、每组 2 个残差块）
        widen: 宽度系数（4 表示通道数为 base 的 4 倍）
        num_classes: 分类数
        dropout: 残差块内 dropout
    """

    def __init__(self, depth: int = 16, widen: int = 4, num_classes: int = 10, dropout: float = 0.3):
        super().__init__()
        assert (depth - 4) % 6 == 0, "depth 必须为 6n+4"
        n = (depth - 4) // 6
        widths = [16, 16 * widen, 32 * widen, 64 * widen]

        self.conv0 = nn.Conv2d(3, widths[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.group1 = self._make_group(widths[0], widths[1], n, stride=1, dropout=dropout)
        self.group2 = self._make_group(widths[1], widths[2], n, stride=2, dropout=dropout)
        self.group3 = self._make_group(widths[2], widths[3], n, stride=2, dropout=dropout)
        self.bn = nn.BatchNorm2d(widths[3])
        self.fc = nn.Linear(widths[3], num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    @staticmethod
    def _make_group(in_planes: int, out_planes: int, n: int, stride: int, dropout: float) -> nn.Sequential:
        layers = [BasicBlock(in_planes, out_planes, stride, dropout)]
        for _ in range(n - 1):
            layers.append(BasicBlock(out_planes, out_planes, 1, dropout))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv0(x)
        x = self.group1(x)
        x = self.group2(x)
        x = self.group3(x)
        x = F.relu(self.bn(x), inplace=True)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


def build_model(num_classes: int = 10, depth: int = 16, widen: int = 4, dropout: float = 0.3) -> WideResNet:
    return WideResNet(depth=depth, widen=widen, num_classes=num_classes, dropout=dropout)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = build_model()
    x = torch.randn(2, 3, 32, 32)
    print("输出形状:", m(x).shape)
    print(f"参数量: {count_parameters(m) / 1e6:.2f}M")