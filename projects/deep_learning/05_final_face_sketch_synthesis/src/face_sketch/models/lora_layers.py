"""算子四与方向 B 融合核心组件：零偏初始化 LoRA 低秩线性层与潜空间受控加噪调度契约。"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """冻结原始权重 W_0，并联低秩增量 ΔW = (alpha / r) * B @ A。

    采用 A ~ KaimingUniform、B = 0 的零偏初始化，保证训练第 0 步 ΔW = 0，完整继承预训练流形。
    """

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        if rank < 1 or alpha <= 0:
            raise ValueError("LoRA rank 与 alpha 必须为正")
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.scaling = alpha / float(rank)

        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)

        self.lora_a = nn.Parameter(torch.empty((rank, self.in_features), dtype=base.weight.dtype, device=base.weight.device))
        self.lora_b = nn.Parameter(torch.zeros((self.out_features, rank), dtype=base.weight.dtype, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def compression_ratio(self) -> float:
        """返回可训练低秩参数量占原始线性层权重参数量的比例。"""
        lora_params = self.lora_a.numel() + self.lora_b.numel()
        return lora_params / float(self.base.weight.numel())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = (x @ self.lora_a.t()) @ self.lora_b.t()
        return base_out + self.scaling * delta


def inject_lora_into_linear_layers(
    root: nn.Module,
    target_suffixes: tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out.0"),
    rank: int = 16,
    alpha: float = 16.0,
) -> int:
    """将模块树中匹配目标后缀的 nn.Linear 原地替换为冻结底座的 LoRALinear，返回注入层数。"""
    for param in root.parameters():
        param.requires_grad_(False)

    matched: list[tuple[nn.Module, str, nn.Linear]] = []
    for module_name, module in root.named_modules():
        for child_name, child in module.named_children():
            full_name = f"{module_name}.{child_name}" if module_name else child_name
            if isinstance(child, nn.Linear) and any(full_name.endswith(sfx) for sfx in target_suffixes):
                matched.append((module, child_name, child))

    for parent, attr_name, linear in matched:
        setattr(parent, attr_name, LoRALinear(linear, rank=rank, alpha=alpha))
    return len(matched)


class LatentFusionSchedule:
    """方向 B（cGAN 先验引导的潜空间扩散精修）闭合加噪与频域信噪比计算器。"""

    def __init__(self, num_train_timesteps: int = 1000, beta_start: float = 0.00085, beta_end: float = 0.012) -> None:
        if num_train_timesteps < 10:
            raise ValueError("num_train_timesteps 过小")
        self.num_train_timesteps = num_train_timesteps
        # 采用 Stable Diffusion 标准 scaled_linear 噪声方差调度：beta_t = linspace(sqrt(b_start), sqrt(b_end))^2
        betas = torch.linspace(math.sqrt(beta_start), math.sqrt(beta_end), num_train_timesteps, dtype=torch.float64) ** 2
        alphas = 1.0 - betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0).to(torch.float32)

    def start_timestep(self, strength: float) -> int:
        if not 0.0 < strength < 1.0:
            raise ValueError("重绘强度 strength 须位于 (0, 1) 区间")
        return max(1, min(self.num_train_timesteps - 1, int(round(strength * (self.num_train_timesteps - 1)))))

    def snr(self, timestep: int) -> float:
        alpha_bar = float(self.alphas_cumprod[timestep].item())
        return alpha_bar / max(1.0 - alpha_bar, 1e-8)

    def perturb_gan_latent(
        self,
        z0_gan: torch.Tensor,
        strength: float,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """执行闭合重参数化加噪 z_{t0} = sqrt(alpha_bar_{t0}) * z0_gan + sqrt(1 - alpha_bar_{t0}) * eps。"""
        t0 = self.start_timestep(strength)
        alpha_bar = self.alphas_cumprod[t0].to(device=z0_gan.device, dtype=z0_gan.dtype)
        noise = torch.randn(z0_gan.shape, device=z0_gan.device, dtype=z0_gan.dtype, generator=generator)
        zt = torch.sqrt(alpha_bar) * z0_gan + torch.sqrt(1.0 - alpha_bar) * noise
        return zt, noise, t0
