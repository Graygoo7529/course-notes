"""CUFS 中的 CUHK Student 子集：只使用成对、已配准的 200×250 裁剪图。"""

from pathlib import Path
import re
from collections.abc import Iterable, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
import torch
from torch.utils.data import Dataset

from ..config import ExperimentConfig
from .splits import SubjectPair
from .transforms import prepare_paired_tensors


def match_cuhk(names: Iterable[str]) -> list[SubjectPair]:
    """按身份而非目录顺序配对。M2-008 对 m-008，m1-008 是另一个人。"""
    photos: dict[str, str] = {}
    sketches: dict[str, str] = {}
    for name in names:
        directory, _, filename = name.partition("/")
        if directory not in ("photos", "sketches") or not filename:
            continue
        is_photo = directory == "photos"
        pattern = r"([fm]1?-\d{3}-01)\.jpg" if is_photo else r"([fm][12]?-\d{3}-01)-sz1\.jpg"
        match = re.fullmatch(pattern, filename.lower())
        if match is None:
            raise ValueError(f"未识别的 CUHK 文件名：{name}")
        key = re.sub(r"^([fm])2-", r"\1-", match[1])
        index = photos if is_photo else sketches
        if key in index:
            raise ValueError(f"同一身份出现多份文件：{name} 与 {index[key]}")
        index[key] = name
    if not photos or photos.keys() != sketches.keys():
        raise ValueError(f"CUHK 照片与素描不匹配：{sorted(photos.keys() ^ sketches.keys())}")
    return [SubjectPair(k, "cuhk", photos[k], sketches[k]) for k in sorted(photos)]


def _black_rim(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """只处理触边、局限于外圈的近黑区域，不把头像内部的深色头发当黑边。"""
    value = image.max(axis=2) if image.ndim == 3 else image
    _, labels = cv2.connectedComponents((value < 16).astype(np.uint8))
    border = np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    interior = labels[36:-36, 22:-22]
    rim = np.setdiff1d(border, np.append(np.unique(interior), 0))
    mask = np.isin(labels, rim).astype(np.uint8)
    return np.asarray(cv2.dilate(mask, np.ones((3, 3), np.uint8)), dtype=np.uint8)


def prepare_crop(image: Image.Image, *, sketch: bool, size: int) -> Image.Image:
    if image.size != (200, 250):
        raise ValueError(f"期望 CUHK 配准图 200×250，实际为 {image.size}")
    pixels = np.array(image.convert("L" if sketch else "RGB"))
    mask = _black_rim(pixels)
    if sketch:
        pixels[mask > 0] = 255
        # 扫描稿页眉有小号文件名。仅去除完全位于上方 18 行的孤立小字块。
        _, labels, stats, _ = cv2.connectedComponentsWithStats((pixels < 225).astype(np.uint8))
        small = (stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT] <= 18) & (
            stats[:, cv2.CC_STAT_AREA] < 120
        )
        pixels[small[labels.astype(np.int32)]] = 255
    elif mask.any():
        pixels = cv2.inpaint(pixels, mask, 3, cv2.INPAINT_TELEA)
    padding = ((0, 0), (25, 25)) if sketch else ((0, 0), (25, 25), (0, 0))
    square = np.pad(pixels, padding, constant_values=255)
    return Image.fromarray(square).resize((size, size), Image.Resampling.BICUBIC)


def content_box(size: int) -> tuple[int, int, int, int]:
    """评价与展示均去掉左右补白，防止模型靠预测纯白边提高分数。"""
    pad = round(size * 25 / 250)
    return pad, 0, size - pad, size


def processed(root: Path, member: str) -> Path:
    return root / Path(member).with_suffix(".png")


class CuhkPairs(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """一次载入小样本子集。单进程读取，同一随机源同时裁剪、翻转照片和素描。"""

    def __init__(self, cfg: ExperimentConfig, pairs: Sequence[SubjectPair], *, augment: bool):
        self.cfg = cfg.data
        self.augment = augment
        self.rng = np.random.default_rng(cfg.train.seed)
        root = cfg.paths.processed_data_dir
        self.images = [
            (np.array(Image.open(processed(root, p.photo_relpath)).convert("RGB")),
             np.array(Image.open(processed(root, p.sketch_relpath)).convert("L")))
            for p in pairs
        ]

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return prepare_paired_tensors(
            *self.images[index], target_size=self.cfg.image_size, augment=self.augment,
            jitter_margin=self.cfg.jitter_crop_margin, flip_prob=self.cfg.horizontal_flip_prob, rng=self.rng,
        )
