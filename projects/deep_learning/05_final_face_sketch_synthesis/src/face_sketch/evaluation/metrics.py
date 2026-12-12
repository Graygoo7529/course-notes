"""统一定量指标算子：PSNR、标准 11×11 高斯窗 SSIM 以及多随机种子采样多样性。"""

from __future__ import annotations

import math
from collections.abc import Sequence
import torch
import torch.nn.functional as F


def denormalize_to_unit(tensor: torch.Tensor) -> torch.Tensor:
    """将 [-1, 1] 模型输出张量安全转换并裁剪至 [0, 1] 评测区间。"""
    return torch.clamp((tensor.to(torch.float32) + 1.0) * 0.5, 0.0, 1.0)


def compute_psnr(pred_unit: torch.Tensor, target_unit: torch.Tensor, max_val: float = 1.0) -> float:
    """在 [0, 1] 归一化图像张量 (B, C, H, W) 上计算样本平均峰值信噪比 (dB)。"""
    if pred_unit.shape != target_unit.shape or pred_unit.ndim != 4:
        raise ValueError("pred_unit 与 target_unit 须为形状一致的 4D 张量 (B, C, H, W)")
    mse_per_sample = torch.mean((pred_unit.to(torch.float64) - target_unit.to(torch.float64)) ** 2, dim=(1, 2, 3))
    psnr_per_sample = 10.0 * torch.log10((max_val * max_val) / torch.clamp(mse_per_sample, min=1e-12))
    return float(psnr_per_sample.mean().item())


def _gaussian_window_2d(window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) * 0.5
    g1d = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)
    return g2d.view(1, 1, window_size, window_size).expand(channels, 1, window_size, window_size).contiguous()


def compute_ssim(
    pred_unit: torch.Tensor,
    target_unit: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    max_val: float = 1.0,
) -> float:
    """按 Wang et al. (2004) 标准 11×11 高斯加权窗在 [0, 1] 张量上计算结构相似性 SSIM。"""
    if pred_unit.shape != target_unit.shape or pred_unit.ndim != 4:
        raise ValueError("pred_unit 与 target_unit 须为形状一致的 4D 张量 (B, C, H, W)")
    x = pred_unit.to(torch.float32)
    y = target_unit.to(torch.float32)
    channels = x.shape[1]
    window = _gaussian_window_2d(window_size, sigma, channels, x.device, x.dtype)
    pad = window_size // 2

    mu_x = F.conv2d(x, window, padding=pad, groups=channels)
    mu_y = F.conv2d(y, window, padding=pad, groups=channels)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = torch.clamp(F.conv2d(x * x, window, padding=pad, groups=channels) - mu_x_sq, min=0.0)
    sigma_y_sq = torch.clamp(F.conv2d(y * y, window, padding=pad, groups=channels) - mu_y_sq, min=0.0)
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=channels) - mu_xy

    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = numerator / denominator
    val = float(ssim_map.mean().item())
    if not math.isfinite(val):
        raise RuntimeError("SSIM 计算出现非有限数值")
    return val


def compute_multiseed_diversity(samples_unit: Sequence[torch.Tensor]) -> float:
    """对同一输入人脸在不同随机噪声种子下生成的多张 [0, 1] 素描计算两两平均结构差异，衡量笔触发散度。"""
    if len(samples_unit) < 2:
        raise ValueError("计算多采样多样性至少需要 2 个不同随机种子的输出")
    diffs: list[float] = []
    n = len(samples_unit)
    for i in range(n):
        for j in range(i + 1, n):
            if samples_unit[i].shape != samples_unit[j].shape:
                raise ValueError("不同种子的输出张量形状不一致")
            diffs.append(float(torch.mean(torch.abs(samples_unit[i] - samples_unit[j])).item()))
    return sum(diffs) / float(len(diffs))
