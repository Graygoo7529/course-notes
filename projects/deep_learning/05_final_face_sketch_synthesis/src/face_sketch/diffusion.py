"""SD 1.5 走真实 Diffusers 调度器；与教学用的闭式加噪算子分开。"""

import hashlib
import json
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


def warm_start(unet: torch.nn.Module, folder: Path, expected: dict, keys: list[str]) -> dict:
    """只继承同一实验的 U-Net LoRA；不把权重初始化当作恢复 AdamW。"""
    from diffusers.utils import convert_unet_state_dict_to_peft
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    for name, value in expected.items():
        if run.get(name) != value:
            raise ValueError(f"初始 LoRA 的 {name} 与当前配置不符")
    if (folder / "train_keys.txt").read_text(encoding="utf-8").splitlines() != keys:
        raise ValueError("初始 LoRA 的训练清单与当前数据不符")
    path = folder / "pytorch_lora_weights.safetensors"
    saved = load_file(path)
    if not all(k.startswith("unet.") for k in saved):
        raise ValueError("仅支持本项目导出的 U-Net LoRA")
    state = convert_unet_state_dict_to_peft({k.removeprefix("unet."): v for k, v in saved.items()})
    target = get_peft_model_state_dict(unet)
    if state.keys() != target.keys() or any(
        v.shape != target[k].shape or not torch.isfinite(v).all() for k, v in state.items()
    ):
        raise ValueError("初始 LoRA 的层名、形状或数值异常")
    set_peft_model_state_dict(unet, state)
    loaded = get_peft_model_state_dict(unet)
    if not all(torch.equal(loaded[k].cpu(), v) for k, v in state.items()):
        raise ValueError("LoRA 权重重载后与保存值不一致")
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "total_steps": run.get("total_steps", run["steps"]), "seed": run["seed"]}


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
