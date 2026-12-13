"""显式不可变配置契约：入口一次性加载校验，避免模块级隐式全局状态。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib
from typing import Literal

AdvMode = Literal["lsgan", "bce", "hinge"]
NormType = Literal["instance", "batch", "group"]
AmpDtype = Literal["bfloat16", "float16", "float32"]


@dataclass(frozen=True)
class PathsConfig:
    shared_datasets_root: Path
    shared_models_root: Path
    processed_data_dir: Path
    splits_manifest: Path
    checkpoints_dir: Path
    outputs_dir: Path


@dataclass(frozen=True)
class DataConfig:
    dataset_name: str
    image_size: int
    in_channels: int
    sketch_channels: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    split_seed: int
    horizontal_flip_prob: float
    jitter_crop_margin: int

    def __post_init__(self) -> None:
        if self.image_size < 64 or self.image_size % 16 != 0:
            raise ValueError("image_size 必须不小于 64 且为 16 的整数倍")
        if self.in_channels not in (1, 3) or self.sketch_channels != 1:
            raise ValueError("输入通道须为 1 或 3，素描目标通道须为 1")
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6 or min(self.train_ratio, self.val_ratio, self.test_ratio) <= 0:
            raise ValueError("train/val/test 比例均须为正且总和等于 1.0")
        if not 0.0 <= self.horizontal_flip_prob <= 1.0:
            raise ValueError("horizontal_flip_prob 须在 [0, 1] 范围内")
        if self.jitter_crop_margin < 0:
            raise ValueError("jitter_crop_margin 不能为负")


@dataclass(frozen=True)
class ModelConfig:
    base_channels: int
    num_downs: int
    resnet_blocks: int
    use_attention_gate: bool
    norm_type: NormType

    def __post_init__(self) -> None:
        if self.base_channels < 8 or self.num_downs < 2 or self.resnet_blocks < 1:
            raise ValueError("模型通道数、下采样层数与残差块数不满足最小结构约束")
        if self.norm_type not in ("instance", "batch", "group"):
            raise ValueError(f"不支持的归一化类型: {self.norm_type}")


@dataclass(frozen=True)
class GanConfig:
    ndf: int
    n_layers: int
    adv_mode: AdvMode
    use_spectral_norm: bool
    replay_buffer_size: int
    lambda_l1: float
    lambda_feat: float
    lambda_fm: float
    lambda_grad: float

    def __post_init__(self) -> None:
        if self.adv_mode not in ("lsgan", "bce", "hinge"):
            raise ValueError(f"不支持的对抗损失类型: {self.adv_mode}")
        if self.ndf < 8 or self.n_layers < 1 or self.replay_buffer_size < 0:
            raise ValueError("PatchGAN 层数、通道数或缓冲池容量配置非法")
        if min(self.lambda_l1, self.lambda_feat, self.lambda_fm, self.lambda_grad) < 0:
            raise ValueError("损失权重系数不能为负")


@dataclass(frozen=True)
class TrainConfig:
    epochs: int
    decay_start_epoch: int
    batch_size: int
    lr_g: float
    lr_d: float
    beta1: float
    beta2: float
    amp_dtype: AmpDtype
    seed: int

    def __post_init__(self) -> None:
        if self.epochs < 1 or not (0 <= self.decay_start_epoch <= self.epochs):
            raise ValueError("epochs 与 decay_start_epoch 配置非法")
        if self.batch_size < 1 or self.lr_g <= 0 or self.lr_d <= 0:
            raise ValueError("batch_size 与学习率必须为正")
        if self.amp_dtype not in ("bfloat16", "float16", "float32"):
            raise ValueError(f"不支持的混合精度类型: {self.amp_dtype}")


@dataclass(frozen=True)
class DiffusionConfig:
    base_model_id: str
    local_model_dir: Path
    prompt_template: str
    lora_rank: int
    lora_alpha: float
    train_steps: int
    learning_rate: float
    fusion_strength: float
    num_inference_steps: int
    guidance_scale: float
    diversity_seeds: tuple[int, ...]

    def __post_init__(self) -> None:
        if self.lora_rank < 1 or self.lora_alpha <= 0:
            raise ValueError("LoRA rank 与 alpha 必须为正")
        if not 0.0 < self.fusion_strength < 1.0:
            raise ValueError("fusion_strength (重绘噪声比例 s*) 须严格位于 (0, 1) 内")
        if self.num_inference_steps < 1 or not self.diversity_seeds:
            raise ValueError("推理步数须为正且至少包含一个随机种子")


@dataclass(frozen=True)
class VectorizeConfig:
    block_size: int = 31
    adaptive_c: float = 10.0
    white_floor: int = 235
    min_component_area: int = 6
    approx_epsilon: float = 1.25
    bezier_tension: float = 0.85

    def __post_init__(self) -> None:
        if self.block_size < 3 or self.block_size % 2 == 0:
            raise ValueError("自适应阈值窗口 block_size 必须是不小于 3 的奇数")
        if not 0 <= self.white_floor <= 255 or self.min_component_area < 1:
            raise ValueError("white_floor 或 min_component_area 超出有效范围")
        if self.approx_epsilon < 0 or not 0.0 <= self.bezier_tension <= 1.5:
            raise ValueError("多边形简化容差或贝塞尔张力超出有效范围")


@dataclass(frozen=True)
class ExperimentConfig:
    paths: PathsConfig
    data: DataConfig
    model: ModelConfig
    gan: GanConfig
    train: TrainConfig
    diffusion: DiffusionConfig
    vectorize: VectorizeConfig


def load_experiment_config(path: Path) -> ExperimentConfig:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    paths_raw = raw["paths"]
    diff_raw = raw["diffusion"]
    return ExperimentConfig(
        paths=PathsConfig(
            shared_datasets_root=Path(paths_raw["shared_datasets_root"]),
            shared_models_root=Path(paths_raw["shared_models_root"]),
            processed_data_dir=Path(paths_raw["processed_data_dir"]),
            splits_manifest=Path(paths_raw["splits_manifest"]),
            checkpoints_dir=Path(paths_raw["checkpoints_dir"]),
            outputs_dir=Path(paths_raw["outputs_dir"]),
        ),
        data=DataConfig(**raw["data"]),
        model=ModelConfig(**raw["model"]),
        gan=GanConfig(**raw["gan"]),
        train=TrainConfig(**raw["train"]),
        diffusion=DiffusionConfig(
            base_model_id=diff_raw["base_model_id"],
            local_model_dir=Path(diff_raw["local_model_dir"]),
            prompt_template=diff_raw["prompt_template"],
            lora_rank=int(diff_raw["lora_rank"]),
            lora_alpha=float(diff_raw["lora_alpha"]),
            train_steps=int(diff_raw["train_steps"]),
            learning_rate=float(diff_raw["learning_rate"]),
            fusion_strength=float(diff_raw["fusion_strength"]),
            num_inference_steps=int(diff_raw["num_inference_steps"]),
            guidance_scale=float(diff_raw["guidance_scale"]),
            diversity_seeds=tuple(int(s) for s in diff_raw["diversity_seeds"]),
        ),
        vectorize=VectorizeConfig(**raw["vectorize"]),
    )
