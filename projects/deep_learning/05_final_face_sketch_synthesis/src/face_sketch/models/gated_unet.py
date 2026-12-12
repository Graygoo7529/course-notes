"""算子二与算子三共用生成器：带可开关轻量注意力门控跳跃连接 (Attention Gate) 的对称 U-Net。"""

from __future__ import annotations

import torch
import torch.nn as nn


class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionGate(nn.Module):
    """用深层上采样语义信号 u_k 过滤浅层跳跃连接特征 e_k，放行五官边缘并抑制皮肤光影杂斑。"""

    def __init__(self, skip_channels: int, gating_channels: int, inter_channels: int | None = None) -> None:
        super().__init__()
        mid = inter_channels if inter_channels is not None else max(8, skip_channels // 2)
        self.w_skip = nn.Sequential(
            nn.Conv2d(skip_channels, mid, kernel_size=1, bias=False),
            nn.InstanceNorm2d(mid),
        )
        self.w_gate = nn.Sequential(
            nn.Conv2d(gating_channels, mid, kernel_size=1, bias=False),
            nn.InstanceNorm2d(mid),
        )
        self.psi = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, skip: torch.Tensor, gating: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = self.psi(self.w_skip(skip) + self.w_gate(gating))
        return skip * alpha, alpha


class GatedUNetGenerator(nn.Module):
    """支持注意力门控开关与多尺度特征提取的 U-Net 生成器。

    当 use_attention_gate=False 时，严格退化为标准对称跳跃连接 U-Net，用于单变量架构消融。
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 64,
        num_downs: int = 4,
        use_attention_gate: bool = True,
    ) -> None:
        super().__init__()
        if num_downs < 2:
            raise ValueError("num_downs 至少为 2")
        self.num_downs = num_downs
        self.use_attention_gate = use_attention_gate

        enc_channels = [min(base_channels * (2**i), base_channels * 8) for i in range(num_downs)]
        bottleneck_ch = min(base_channels * (2**num_downs), base_channels * 8)

        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev_ch = in_channels
        for ch in enc_channels:
            self.encoders.append(_DoubleConv(prev_ch, ch))
            self.pools.append(nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1, bias=False))
            prev_ch = ch

        self.bottleneck = _DoubleConv(prev_ch, bottleneck_ch)

        self.upsamplers = nn.ModuleList()
        self.gates = nn.ModuleList()
        self.decoders = nn.ModuleList()

        cur_ch = bottleneck_ch
        for skip_ch in reversed(enc_channels):
            self.upsamplers.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.ReflectionPad2d(1),
                    nn.Conv2d(cur_ch, skip_ch, kernel_size=3, bias=False),
                    nn.InstanceNorm2d(skip_ch),
                    nn.ReLU(inplace=True),
                )
            )
            self.gates.append(AttentionGate(skip_ch, skip_ch) if use_attention_gate else nn.Identity())
            self.decoders.append(_DoubleConv(skip_ch * 2, skip_ch))
            cur_ch = skip_ch

        self.head = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(base_channels, out_channels, kernel_size=3),
            nn.Tanh(),
        )

    def forward_with_intermediates(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """同时返回预测素描、编码—解码多尺度特征列表以及门控注意力热力图列表。"""
        skips: list[torch.Tensor] = []
        h = x
        for enc, pool in zip(self.encoders, self.pools, strict=True):
            feat = enc(h)
            skips.append(feat)
            h = pool(feat)

        bottleneck_feat = self.bottleneck(h)
        h = bottleneck_feat
        decoder_features: list[torch.Tensor] = [bottleneck_feat]
        gate_maps: list[torch.Tensor] = []

        for up, gate, dec, skip in zip(self.upsamplers, self.gates, self.decoders, reversed(skips), strict=True):
            u = up(h)
            if self.use_attention_gate:
                assert isinstance(gate, AttentionGate)
                filtered_skip, alpha = gate(skip, u)
                gate_maps.append(alpha)
            else:
                filtered_skip = skip
            h = dec(torch.cat([filtered_skip, u], dim=1))
            decoder_features.append(h)

        out = self.head(h)
        return out, tuple(decoder_features), tuple(gate_maps)

    def extract_multiscale_features(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """提取瓶颈与各解码尺度的对称融合特征图，供多尺度 U-Net 特征损失使用。"""
        _, features, _ = self.forward_with_intermediates(x)
        return features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _, _ = self.forward_with_intermediates(x)
        return out
