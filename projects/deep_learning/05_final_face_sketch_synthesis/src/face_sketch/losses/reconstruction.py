"""像素重构与显式 Sobel 梯度幅值/方向结构损失。"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientStructureLoss(nn.Module):
    """约束素描线条的一阶水平/垂直差分与梯度陡峭度一致性，缓解回归边缘发虚。"""

    kernel_x: torch.Tensor
    kernel_y: torch.Tensor

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 8.0
        sobel_y = sobel_x.t().contiguous()
        self.register_buffer("kernel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("kernel_y", sobel_y.view(1, 1, 3, 3))

    def _gradients(self, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        channels = img.shape[1]
        kx = self.kernel_x.to(dtype=img.dtype, device=img.device).expand(channels, 1, 3, 3)
        ky = self.kernel_y.to(dtype=img.dtype, device=img.device).expand(channels, 1, 3, 3)
        padded = F.pad(img, (1, 1, 1, 1), mode="reflect")
        gx = F.conv2d(padded, kx, groups=channels)
        gy = F.conv2d(padded, ky, groups=channels)
        mag = torch.sqrt(gx * gx + gy * gy + self.eps)
        return gx, gy, mag

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        gx_p, gy_p, mag_p = self._gradients(pred)
        gx_t, gy_t, mag_t = self._gradients(target)
        return F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t) + F.l1_loss(mag_p, mag_t)
