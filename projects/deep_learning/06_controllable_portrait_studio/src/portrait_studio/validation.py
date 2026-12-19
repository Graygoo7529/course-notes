"""05 已配准 CUHK 资产的只读入口。验证与结构训练各用独立清单摘要，不开放测试图。"""

from dataclasses import dataclass
from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .assets import SPLIT_HASH
from .generators import GatedUNetGenerator, ResFCNGenerator


PAIRS_HASH = "f0b34e3e696fad7284b48f599f7803a7d8312f9fc1a8e0c06c24905459899814"
TRAIN_HASH = "d5ab2ac536cba13f8f6866b06224d1c95f20992b98c023bcc388b681312b961b"
WEIGHTS = {
    "cnn": ("cnn", "b5dadd021a70b66adc03ab6c059b4c2ff74019a1a817d5e55ff3cb916f3ed87d"),
    "unet": ("unet-gn", "d0aae7c54d8eaa032ef87130c89512b88ef6d39d4f5e9598488b88b7cd08e843"),
    "gan": ("gan-gn", "2bf27117af072aa0bdeacb4bcbe60b9c6ce60e510bc5bf2511ee6bac79474670"),
}
PAD = round(256 * 25 / 250)  # 原始补边 25，缩放到训练尺寸后为 26
CONTENT = (PAD, 0, 256 - PAD, 256)
SIZE = (384, 480)


def local(root: Path, relative: str | Path) -> Path:
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root.resolve(strict=True)):
        raise ValueError(f"资产超出指定目录：{relative}")
    return path


def checked(root: Path, relative: str | Path, digest: str) -> Path:
    path = local(root, relative)
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"权重或清单校验失败：{relative}")
    return path


@dataclass(frozen=True)
class Pair:
    subject: str
    photo: torch.Tensor
    sketch: torch.Tensor
    photo_sha256: str


def _input(data: bytes, mode: str) -> torch.Tensor:
    with Image.open(BytesIO(data)) as image:
        if image.format != "PNG" or image.size != (256, 256) or image.mode != mode:
            raise ValueError(f"需要配准补白后的 256×256 {mode} PNG")
        pixels = np.asarray(image, dtype=np.float32)/127.5 - 1
    chw = pixels.transpose(2, 0, 1) if mode == "RGB" else pixels[None]
    return torch.from_numpy(np.ascontiguousarray(chw))[None]


def validation_pairs(root: Path) -> list[Pair]:
    return _pairs(root, training=False)


def training_pairs(root: Path) -> list[Pair]:
    return _pairs(root, training=True)


def _pairs(root: Path, *, training: bool) -> list[Pair]:
    data = local(root, "data/splits/cuhk_subject_splits.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != SPLIT_HASH:
        raise ValueError("CUHK 划分校验失败")
    split = json.loads(data)
    subsets = [split[key] for key in ("train", "val", "test")]
    if [len(s) for s in subsets] != [131, 19, 38] or len({r["subject_id"] for s in subsets for r in s}) != 188:
        raise ValueError("划分数量或身份互斥检查失败")
    inputs = []
    digest = sha256()
    for row in split["train" if training else "val"]:
        files = []
        for key in ("photo_relpath", "sketch_relpath"):
            rel = Path("data/processed/cuhk_256") / Path(row[key]).with_suffix(".png")
            raw = local(root, rel).read_bytes()
            digest.update(sha256(raw).digest())
            files.append(raw)
        inputs.append((row["subject_id"], *files))
    if digest.hexdigest() != (TRAIN_HASH if training else PAIRS_HASH):
        raise ValueError("图像内容或顺序与登记版本不符")
    return [Pair(name, _input(x, "RGB"), _input(y, "L"), sha256(x).hexdigest()) for name, x, y in inputs]


def load_generator(root: Path, route: str, device: str) -> torch.nn.Module:
    folder, expected = WEIGHTS[route]
    path = checked(root, f"outputs/pilot/{folder}/best.pt", expected)
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (state["route"] != route or state["split_sha256"] != SPLIT_HASH or state["size"] != 256
            or (route != "cnn" and state["norm_type"] != "group")):
        raise ValueError("生成器路线、划分、尺寸或归一化不符")
    model = ResFCNGenerator() if route == "cnn" else GatedUNetGenerator()
    model.load_state_dict(state["generator"], strict=True)
    return model.to(device).eval()


def _unit(x: torch.Tensor) -> torch.Tensor:
    return ((x.float()+1)*0.5).clamp(0, 1)


def portrait(x: torch.Tensor) -> Image.Image:
    """与 05 一样先截断到 8 位，再去补白和放大；不是评价指标的输入。"""
    if x.shape not in ((1, 3, 256, 256), (1, 1, 256, 256)) or not torch.isfinite(x).all():
        raise ValueError("需要有限的 256×256 配准图")
    pixels = (_unit(x[0].cpu())*255).byte().permute(1, 2, 0).numpy()
    return Image.fromarray(pixels.squeeze()).crop(CONTENT).convert("RGB").resize(SIZE, Image.Resampling.BICUBIC)


def scores(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """05 evaluation/metrics.py 的单人单通道口径，去左右白边、11×11 高斯窗。"""
    if pred.shape != (1, 1, 256, 256) or target.shape != pred.shape:
        raise ValueError("只接受单张 256×256 配对灰度稿")
    x, y = (_unit(t[..., CONTENT[0]:CONTENT[2]]) for t in (pred, target))
    axis = torch.arange(-5, 6, device=x.device, dtype=torch.float32)
    g = torch.exp(-axis.square()/(2*1.5**2))
    g = g/g.sum()
    window = torch.outer(g, g)[None, None]

    def mean(z: torch.Tensor) -> torch.Tensor:
        return F.conv2d(z, window, padding=5)

    u, v = mean(x), mean(y)
    vx = (mean(x*x)-u*u).clamp_min(0)
    vy = (mean(y*y)-v*v).clamp_min(0)
    cov = mean(x*y)-u*v
    ssim = ((2*u*v+0.01**2)*(2*cov+0.03**2) /
            ((u*u+v*v+0.01**2)*(vx+vy+0.03**2))).mean()
    mse = (x.double()-y.double()).square().mean()
    return {"mae": (x-y).abs().mean().item(), "ssim": ssim.item(),
            "psnr": (10*torch.log10(1/mse.clamp_min(1e-12))).item()}
