"""算子三判别器：70×70 感受野条件 PatchGAN（支持谱归一化开关与中间层特征匹配输出）。"""

from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm


@dataclass(frozen=True)
class PatchGANOutput:
    logits: torch.Tensor
    features: tuple[torch.Tensor, ...]


class ConditionalPatchGAN(nn.Module):
    """马尔可夫局部纹理条件判别器 D(x, y)。

    默认 n_layers=3 时，对 256×256 输入输出 30×30 评分网格，单格点有效感受野精确为 70×70。
    """

    def __init__(
        self,
        photo_channels: int = 3,
        sketch_channels: int = 1,
        ndf: int = 64,
        n_layers: int = 3,
        use_spectral_norm: bool = True,
    ) -> None:
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers 至少为 1")
        self.n_layers = n_layers
        self.use_spectral_norm = use_spectral_norm

        def maybe_sn(conv: nn.Conv2d) -> nn.Module:
            return spectral_norm(conv) if use_spectral_norm else conv

        in_ch = photo_channels + sketch_channels
        stages: list[nn.Module] = [
            nn.Sequential(
                maybe_sn(nn.Conv2d(in_ch, ndf, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            )
        ]

        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            stages.append(
                nn.Sequential(
                    maybe_sn(
                        nn.Conv2d(
                            ndf * nf_mult_prev,
                            ndf * nf_mult,
                            kernel_size=4,
                            stride=2,
                            padding=1,
                            bias=use_spectral_norm,
                        )
                    ),
                    nn.Identity() if use_spectral_norm else nn.InstanceNorm2d(ndf * nf_mult),
                    nn.LeakyReLU(0.2, inplace=True),
                )
            )

        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        stages.append(
            nn.Sequential(
                maybe_sn(
                    nn.Conv2d(
                        ndf * nf_mult_prev,
                        ndf * nf_mult,
                        kernel_size=4,
                        stride=1,
                        padding=1,
                        bias=use_spectral_norm,
                    )
                ),
                nn.Identity() if use_spectral_norm else nn.InstanceNorm2d(ndf * nf_mult),
                nn.LeakyReLU(0.2, inplace=True),
            )
        )

        self.feature_stages = nn.ModuleList(stages)
        self.head = maybe_sn(nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1))

    @staticmethod
    def compute_receptive_field(n_layers: int = 3) -> int:
        """利用逆向递推 R_{l-1} = s_l * R_l + (k_l - s_l) 精确计算单格点感受野尺寸。"""
        rf = 1
        # 末两层为 k=4, stride=1；前 n_layers 层为 k=4, stride=2
        strides = [2] * n_layers + [1, 1]
        for s in reversed(strides):
            rf = s * rf + (4 - s)
        return rf

    def forward(self, photo: torch.Tensor, sketch: torch.Tensor) -> PatchGANOutput:
        h = torch.cat([photo, sketch], dim=1)
        feats: list[torch.Tensor] = []
        for stage in self.feature_stages:
            h = stage(h)
            feats.append(h)
        logits = self.head(h)
        return PatchGANOutput(logits=logits, features=tuple(feats))
