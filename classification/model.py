"""
1D-CNN 分类模型（同学 3）

结构按 docs/ssvep.md 第五节：
    EEG 输入 (2 × 500)
    → Conv1D → BatchNorm → ReLU → Pooling
    → Conv1D → ReLU → Pooling
    → Global Pooling
    → Dense
    → 4 类输出（10 / 12 / 15 / 18 Hz）

依赖：pip install torch
"""

import numpy as np
import torch
import torch.nn as nn


class SSVEPNet(nn.Module):
    def __init__(self, n_channels=2, n_classes=4, n_filters1=16, n_filters2=32, dropout=0.3):
        super().__init__()

        # 第一层卷积核 25 个采样点 = 0.1 秒（250Hz），能覆盖 10~18Hz 的一个周期左右
        self.block1 = nn.Sequential(
            nn.Conv1d(n_channels, n_filters1, kernel_size=25, padding=12),
            nn.BatchNorm1d(n_filters1),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        # 第二层卷积：在降采样后的信号上继续提取特征
        self.block2 = nn.Sequential(
            nn.Conv1d(n_filters1, n_filters2, kernel_size=11, padding=5),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        # 全局池化：把时间维度压缩掉，只保留每个滤波器的平均响应强度
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters2, n_classes)

    def forward(self, x):
        # x: (batch, 通道数, 采样点数)
        x = self.block1(x)
        x = self.block2(x)
        x = self.global_pool(x).squeeze(-1)
        x = self.dropout(x)
        return self.fc(x)   # 输出 logits，交叉熵损失里自带 softmax


def normalize(X):
    """
    每个窗口、每个通道单独做 z-score 标准化。
    不同受试者、不同电极接触情况下幅值差别很大，标准化后模型只关注波形和频率。
    X: (N, 通道数, 采样点数)
    """
    X = np.asarray(X, dtype=np.float32)
    mean = X.mean(axis=-1, keepdims=True)
    std = X.std(axis=-1, keepdims=True) + 1e-6
    return (X - mean) / std


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 快速自检：输入 (8, 2, 500)，输出应为 (8, 4)
    net = SSVEPNet()
    out = net(torch.randn(8, 2, 500))
    print("输出形状：", tuple(out.shape))
    print("参数量：", count_parameters(net))
