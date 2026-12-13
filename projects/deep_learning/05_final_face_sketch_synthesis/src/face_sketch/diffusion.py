"""SD 1.5 走真实 Diffusers 调度器；与教学用的闭式加噪算子分开。"""

import hashlib
from pathlib import Path

from PIL import Image
import torch

from .config import DiffusionConfig
from .data.cuhk import content_box

REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
WEIGHTS = {
    "unet/diffusion_pytorch_model.fp16.safetensors": "c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21",
    "vae/diffusion_pytorch_model.fp16.safetensors": "4fbcf0ebe55a0984f5a5e00d8c4521d52359af7229bb4d81890039d2aa16dd7c",
    "text_encoder/model.fp16.safetensors": "77795e2023adcf39bc29a884661950380bd093cf0750a966d473d1718dc9ef4e",
    "safety_checker/model.fp16.safetensors": "08902f19b1cfebd7c989f152fc0507bef6898c706a91d666509383122324b511",
}
PORTRAIT_SIZE = (384, 480)


def verify_weights(root: Path) -> None:
    for name, expected in WEIGHTS.items():
        with (root / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"SD 1.5 权重校验失败：{name}")


def load_pipeline(cfg: DiffusionConfig):
    from diffusers import StableDiffusionImg2ImgPipeline

    verify_weights(cfg.local_model_dir)
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        str(cfg.local_model_dir), variant="fp16", dtype=torch.float16, local_files_only=True, use_safetensors=True,
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe


def portrait(square: Image.Image) -> Image.Image:
    """扩散训练和图生图共用 4:5 构图，避免把 CNN 的白色补边当作风格来学习。"""
    return square.crop(content_box(square.width)).convert("RGB").resize(PORTRAIT_SIZE, Image.Resampling.BICUBIC)
