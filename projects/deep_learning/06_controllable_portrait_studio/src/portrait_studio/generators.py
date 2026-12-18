"""05 / 07a3858 的 Res-FCN 与门控 U-Net 验证结构。保留权重键，不含训练时的特征输出。"""

import torch
from torch import nn


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(channels, channels, 3, bias=False),
            nn.InstanceNorm2d(channels), nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1), nn.Conv2d(channels, channels, 3, bias=False),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResFCNGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        layers: list[nn.Module] = [
            nn.ReflectionPad2d(3), nn.Conv2d(3, 64, 7, bias=False),
            nn.InstanceNorm2d(64), nn.ReLU(inplace=True),
        ]
        for ch in (64, 128):
            layers.extend([nn.ReflectionPad2d(1), nn.Conv2d(ch, ch*2, 3, stride=2, bias=False),
                           nn.InstanceNorm2d(ch*2), nn.ReLU(inplace=True)])
        layers.extend(_ResidualBlock(256) for _ in range(6))
        for ch in (256, 128):
            layers.extend([nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                           nn.ReflectionPad2d(1), nn.Conv2d(ch, ch//2, 3, bias=False),
                           nn.InstanceNorm2d(ch//2), nn.ReLU(inplace=True)])
        layers.extend([nn.ReflectionPad2d(3), nn.Conv2d(64, 1, 7), nn.Tanh()])
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _DoubleConv(nn.Module):
    def __init__(self, source: int, dest: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(source, dest, 3, bias=False),
            nn.GroupNorm(8, dest), nn.LeakyReLU(0.2, inplace=True),
            nn.ReflectionPad2d(1), nn.Conv2d(dest, dest, 3, bias=False),
            nn.GroupNorm(8, dest), nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionGate(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        mid = channels//2
        self.w_skip = nn.Sequential(nn.Conv2d(channels, mid, 1, bias=False), nn.GroupNorm(8, mid))
        self.w_gate = nn.Sequential(nn.Conv2d(channels, mid, 1, bias=False), nn.GroupNorm(8, mid))
        self.psi = nn.Sequential(nn.ReLU(inplace=True), nn.Conv2d(mid, 1, 1), nn.Sigmoid())

    def forward(self, skip: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return skip * self.psi(self.w_skip(skip) + self.w_gate(up))


class GatedUNetGenerator(nn.Module):
    """监督 U-Net 与 cGAN 的生成器结构相同，训练目标及权重不同。"""

    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.decoders = nn.ModuleList()
        widths = (64, 128, 256, 512)
        source = 3
        for ch in widths:
            self.encoders.append(_DoubleConv(source, ch))
            self.pools.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1, bias=False))
            source = ch
        self.bottleneck = _DoubleConv(512, 512)
        for ch in reversed(widths):
            self.upsamplers.append(nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.ReflectionPad2d(1), nn.Conv2d(source, ch, 3, bias=False),
                nn.GroupNorm(8, ch), nn.ReLU(inplace=True),
            ))
            self.gates.append(AttentionGate(ch))
            self.decoders.append(_DoubleConv(ch*2, ch))
            source = ch
        self.head = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(64, 1, 3), nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for enc, pool in zip(self.encoders, self.pools, strict=True):
            skips.append(enc(x))
            x = pool(skips[-1])
        x = self.bottleneck(x)
        for up, gate, dec, skip in zip(self.upsamplers, self.gates, self.decoders, reversed(skips), strict=True):
            u = up(x)
            x = dec(torch.cat([gate(skip, u), u], dim=1))
        return self.head(x)
