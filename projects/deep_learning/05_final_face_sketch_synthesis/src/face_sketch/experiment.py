"""三条配对训练路线共用的模型构造、数据划分与验证口径。"""

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import ExperimentConfig
from .data import SplitManifest
from .data.cuhk import content_box
from .evaluation import compute_psnr, compute_ssim, denormalize_to_unit
from .models import GatedUNetGenerator, ResFCNGenerator


def load_split(cfg: ExperimentConfig) -> tuple[SplitManifest, str]:
    path = cfg.paths.splits_manifest
    split = SplitManifest.load_json(path)
    if split.dataset_name != cfg.data.dataset_name or split.seed != cfg.data.split_seed:
        raise ValueError("数据集或种子与清单不符，请先检查 prepare_dataset.py 的输出")
    # Windows 与 Linux 检出的换行符可能不同。
    return split, hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def generator(cfg: ExperimentConfig, route: str, norm_type: str | None = None) -> nn.Module:
    if cfg.data.in_channels != 3:
        raise ValueError("当前配对训练使用 RGB 照片")
    model = cfg.model
    if route == "cnn":
        return ResFCNGenerator(base_channels=model.base_channels, num_downs=2, num_blocks=model.resnet_blocks)
    if route in ("unet", "gan"):
        return GatedUNetGenerator(base_channels=model.base_channels, num_downs=model.num_downs,
                                  use_attention_gate=model.use_attention_gate, norm_type=norm_type or model.norm_type)
    raise ValueError(f"未知生成路线：{route}")


def load_generator(path: Path, cfg: ExperimentConfig, split_sha: str, expected_route: str) -> nn.Module:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["route"] != expected_route:
        raise ValueError(f"需要 {expected_route} 权重，实际为 {checkpoint['route']}")
    if checkpoint["split_sha256"] != split_sha or checkpoint["size"] != cfg.data.image_size:
        raise ValueError("权重的数据划分或图像尺寸不匹配")
    model = generator(cfg, checkpoint["route"], checkpoint.get("norm_type", "instance"))
    model.load_state_dict(checkpoint["generator"])
    return model


def scores(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    left, _, right, _ = content_box(target.shape[-1])
    x = denormalize_to_unit(prediction[..., left:right])
    y = denormalize_to_unit(target[..., left:right])
    return content_scores(x, y)


def content_scores(x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
    """在不含补边的 [0,1] 单通道图像上比较。"""
    return {"mae": float((x - y).abs().mean()), "psnr": compute_psnr(x, y), "ssim": compute_ssim(x, y)}


@torch.inference_mode()
def validate(model: nn.Module, batches: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    count = 0
    for x, y in batches:
        metrics = scores(model(x.to(device)), y.to(device))
        count += len(x)
        for key, value in metrics.items():
            sums[key] = sums.get(key, 0.0) + len(x) * value
    return {key: total / count for key, total in sums.items()}
