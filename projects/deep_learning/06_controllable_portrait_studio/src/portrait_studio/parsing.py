"""04 的 CelebAMask-HQ 19 类解析。只对规范单人头像做分区，不包含检测或对齐。"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import torch
from torch import nn

from .stroke_io import verify


PARSER_SHA = "7914f1dccb37ab2f307703f2593efd74cc327d9db974424dff8d7510b46d85b5"
HAIR = 13
DETAILS = (2, 3, 4, 5, 6, 7, 10, 11, 12)  # 鼻、眼镜、眼睛、眉、嘴和唇


class _Pair(nn.Module):
    def __init__(self, source: int, dest: int):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(source, dest, 3, padding=1), nn.BatchNorm2d(dest), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(dest, dest, 3, padding=1), nn.BatchNorm2d(dest), nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(x))


class _Up(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = _Pair(channels, channels//2)
        self.up = nn.ConvTranspose2d(channels, channels//2, 2, stride=2)

    def forward(self, skip: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return self.conv(torch.cat([skip, self.up(x)], dim=1))


class FaceParser(nn.Module):
    """对齐 switchablenorms/CelebAMask-HQ @ 3f6c45d 的默认参数与键名。"""

    def __init__(self):
        super().__init__()
        self.conv1, self.conv2 = _Pair(3, 16), _Pair(16, 32)
        self.conv3, self.conv4 = _Pair(32, 64), _Pair(64, 128)
        self.center = _Pair(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.up_concat4, self.up_concat3 = _Up(256), _Up(128)
        self.up_concat2, self.up_concat1 = _Up(64), _Up(32)
        self.final = nn.Conv2d(16, 19, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.conv1(x)
        b = self.conv2(self.pool(a))
        c = self.conv3(self.pool(b))
        d = self.conv4(self.pool(c))
        x = self.up_concat4(d, self.center(self.pool(d)))
        x = self.up_concat3(c, x)
        x = self.up_concat2(b, x)
        return self.final(self.up_concat1(a, x))


def load_parser(weight: Path, device: str) -> FaceParser:
    verify(weight, PARSER_SHA)
    net = FaceParser()
    net.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
    return net.to(device).eval()


@torch.inference_mode()
def parse(net: FaceParser, portrait: Image.Image) -> np.ndarray:
    """等比补白到 512 方图。只在 logits 上取 argmax，类别图回映射使用最近邻。"""
    if portrait.size != (384, 480) or portrait.mode != "RGB":
        raise ValueError("需要 384×480 RGB 规范头像")
    square = Image.new("RGB", (480, 480), "white")
    square.paste(portrait, (48, 0))
    rgb = np.asarray(square.resize((512, 512), Image.Resampling.BICUBIC), dtype=np.float32)
    x = torch.from_numpy(rgb/127.5-1).permute(2, 0, 1).contiguous()[None]
    logits = net(x.to(next(net.parameters()).device))
    if logits.shape != (1, 19, 512, 512) or not torch.isfinite(logits).all():
        raise ValueError("人脸解析器输出无效")
    labels = Image.fromarray(logits.argmax(1)[0].byte().cpu().numpy())
    return np.array(labels.resize(square.size, Image.Resampling.NEAREST).crop((48, 0, 432, 480)))


def regions(photo: np.ndarray, draft: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """发区取两域共识，五官保护取并集。IoU 只反映画面间的一致性，不是分割精度。"""
    if photo.shape != draft.shape or photo.ndim != 2:
        raise ValueError("照片与画稿类别图未配准")
    for labels in (photo, draft):
        if labels.dtype != np.uint8 or labels.max() >= 19:
            raise ValueError("需要 19 类整数标签")
    a, b = photo == HAIR, draft == HAIR
    lock = np.isin(photo, DETAILS) | np.isin(draft, DETAILS)
    lock = np.asarray(Image.fromarray(lock.astype(np.uint8)).filter(ImageFilter.MaxFilter(11)), dtype=bool)
    hair = np.asarray(Image.fromarray((a & b).astype(np.uint8)).filter(ImageFilter.MinFilter(7)), dtype=bool)
    iou = int((a & b).sum()) / max(1, int((a | b).sum()))
    writable = int((hair & ~lock).sum())
    ready = (iou >= 0.5 and writable >= 0.01*hair.size
             and all(np.any(photo == eye) for eye in (4, 5)))
    return hair, lock, {
        "photo_hair": int(a.sum()), "draft_hair": int(b.sum()), "hair_iou": iou,
        "writable": writable, "protected": int(lock.sum()), "ready": bool(ready),
    }


def locate_layers(net: FaceParser, photo: Image.Image, draft: Image.Image, labels: np.ndarray,
                  *, mix: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """发区和背景分别取保守交集。混合图只用于定位，不混入作品。"""
    direct = parse(net, draft)
    mixed = parse(net, Image.blend(photo, draft, mix))
    return layer_masks(draft, labels, direct, mixed)


def layer_masks(draft: Image.Image, labels: np.ndarray, direct: np.ndarray,
                mixed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """复用成图和混合稿的解析结果；待核对区域不能改变三路共识。"""
    _, direct_lock, baseline = regions(labels, direct)
    hair, lock, record = regions(labels, mixed)
    lock = lock | direct_lock
    hair = hair & (np.asarray(draft.convert("L")) < 175)
    writable = int((hair & ~lock).sum())
    background = (labels == 0) & (direct == 0) & (mixed == 0)
    background = np.asarray(Image.fromarray(background.astype(np.uint8)).filter(ImageFilter.MinFilter(9)), dtype=bool)
    record.update(direct_iou=baseline["hair_iou"], direct_ready=baseline["ready"],
                  writable=writable, protected=int(lock.sum()),
                  ready=bool(record["ready"] and writable >= 0.01*hair.size))
    return hair, lock, background, record


def locate(net: FaceParser, photo: Image.Image, draft: Image.Image,
           labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """保留 09 的单层定位协议。"""
    hair, lock, _, record = locate_layers(net, photo, draft, labels, mix=0.5)
    return hair, lock, record
