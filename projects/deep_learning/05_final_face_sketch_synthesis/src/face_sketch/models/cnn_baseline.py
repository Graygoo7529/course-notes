"""算子一：无跨层跳跃连接的对称编码—残差—插值反射卷积解码网络 (ResFCNGenerator)。"""

from __future__ import annotations

import torch
import torch.nn as nn


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, bias=False),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResFCNGenerator(nn.Module):
    """端到端全卷积回归基线，使用双线性插值 + 反射填充卷积消除转置卷积棋盘伪影。"""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 64,
        num_downs: int = 2,
        num_blocks: int = 6,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, base_channels, kernel_size=7, bias=False),
            nn.InstanceNorm2d(base_channels),
            nn.ReLU(inplace=True),
        ]

        ch = base_channels
        for _ in range(num_downs):
            layers.extend(
                [
                    nn.ReflectionPad2d(1),
                    nn.Conv2d(ch, ch * 2, kernel_size=3, stride=2, bias=False),
                    nn.InstanceNorm2d(ch * 2),
                    nn.ReLU(inplace=True),
                ]
            )
            ch *= 2

        for _ in range(num_blocks):
            layers.append(_ResidualBlock(ch))

        for _ in range(num_downs):
            next_ch = ch // 2
            layers.extend(
                [
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.ReflectionPad2d(1),
                    nn.Conv2d(ch, next_ch, kernel_size=3, bias=False),
                    nn.InstanceNorm2d(next_ch),
                    nn.ReLU(inplace=True),
                ]
            )
            ch = next_ch

        layers.extend(
            [
                nn.ReflectionPad2d(3),
                nn.Conv2d(base_channels, out_channels, kernel_size=7),
                nn.Tanh(),
            ]
        )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
