"""条件对抗损失（支持 LSGAN / BCE / Hinge 对比消融）与历史假样本重放缓冲池。"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import AdvMode


class AdversarialLoss(nn.Module):
    """统一封装三种对抗损失，便于对比原始 BCE 的梯度饱和与 LSGAN / Hinge 的稳定收敛特性。"""

    def __init__(self, mode: AdvMode = "lsgan") -> None:
        super().__init__()
        if mode not in ("lsgan", "bce", "hinge"):
            raise ValueError(f"不支持的对抗损失模式: {mode}")
        self.mode: AdvMode = mode

    def discriminator_loss(self, real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
        if self.mode == "lsgan":
            loss_real = 0.5 * torch.mean((real_logits - 1.0) ** 2)
            loss_fake = 0.5 * torch.mean(fake_logits**2)
            return loss_real + loss_fake
        if self.mode == "bce":
            real_targets = torch.ones_like(real_logits)
            fake_targets = torch.zeros_like(fake_logits)
            loss_real = F.binary_cross_entropy_with_logits(real_logits, real_targets)
            loss_fake = F.binary_cross_entropy_with_logits(fake_logits, fake_targets)
            return 0.5 * (loss_real + loss_fake)
        # hinge
        loss_real = torch.mean(F.relu(1.0 - real_logits))
        loss_fake = torch.mean(F.relu(1.0 + fake_logits))
        return 0.5 * (loss_real + loss_fake)

    def generator_loss(self, fake_logits: torch.Tensor) -> torch.Tensor:
        if self.mode == "lsgan":
            return 0.5 * torch.mean((fake_logits - 1.0) ** 2)
        if self.mode == "bce":
            targets = torch.ones_like(fake_logits)
            return F.binary_cross_entropy_with_logits(fake_logits, targets)
        # hinge
        return -torch.mean(fake_logits)


class ImageReplayBuffer:
    """历史条件假样本重放缓冲池（同时配对保存条件照片 x 与历史假素描 G(x)）。

    注意：条件 GAN 中判别器接收拼接对 (x, y_fake)，必须成对缓存与替换，决不能把张三的照片和李四的历史假素描错配！
    """

    def __init__(self, max_size: int = 50, seed: int = 2026) -> None:
        if max_size < 0:
            raise ValueError("max_size 不能为负")
        self.max_size = max_size
        self.rng = np.random.default_rng(seed)
        self._photos: list[torch.Tensor] = []
        self._sketches: list[torch.Tensor] = []

    def __len__(self) -> int:
        return len(self._sketches)

    def query(self, photos: torch.Tensor, fake_sketches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        detached_photos = photos.detach()
        detached_sketches = fake_sketches.detach()
        if self.max_size == 0:
            return detached_photos, detached_sketches

        out_photos: list[torch.Tensor] = []
        out_sketches: list[torch.Tensor] = []

        for idx in range(detached_sketches.shape[0]):
            p_item = detached_photos[idx : idx + 1]
            s_item = detached_sketches[idx : idx + 1]
            if len(self._sketches) < self.max_size:
                self._photos.append(p_item.clone())
                self._sketches.append(s_item.clone())
                out_photos.append(p_item)
                out_sketches.append(s_item)
            elif float(self.rng.random()) < 0.5:
                slot = int(self.rng.integers(0, self.max_size))
                old_p = self._photos[slot].to(device=photos.device, dtype=photos.dtype)
                old_s = self._sketches[slot].to(device=fake_sketches.device, dtype=fake_sketches.dtype)
                self._photos[slot] = p_item.clone()
                self._sketches[slot] = s_item.clone()
                out_photos.append(old_p)
                out_sketches.append(old_s)
            else:
                out_photos.append(p_item)
                out_sketches.append(s_item)

        return torch.cat(out_photos, dim=0), torch.cat(out_sketches, dim=0)
