"""人脸相似变换配准与配对照片—素描同步几何增强契约。"""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray
import torch


def align_face_by_eyes(
    image: NDArray[np.uint8],
    left_eye: tuple[float, float],
    right_eye: tuple[float, float],
    output_size: int = 256,
    eye_y_ratio: float = 0.38,
    eye_dist_ratio: float = 0.34,
    border_value: int | tuple[int, int, int] = 255,
) -> NDArray[np.uint8]:
    """根据左右眼中心执行二维相似变换（旋转校正 + 等比缩放平移），输出规范头像。"""
    dx = right_eye[0] - left_eye[0]
    dy = right_eye[1] - left_eye[1]
    dist = float(np.hypot(dx, dy))
    if dist < 4.0:
        raise ValueError("左右眼间距过小，无法执行稳定相似变换配准")

    angle_deg = float(np.degrees(np.arctan2(dy, dx)))
    target_dist = eye_dist_ratio * output_size
    scale = target_dist / dist

    eyes_center = ((left_eye[0] + right_eye[0]) * 0.5, (left_eye[1] + right_eye[1]) * 0.5)
    matrix = cv2.getRotationMatrix2D(eyes_center, angle_deg, scale)
    matrix[0, 2] += output_size * 0.5 - eyes_center[0]
    matrix[1, 2] += output_size * eye_y_ratio - eyes_center[1]

    if image.ndim == 3 and isinstance(border_value, int):
        border_value = (border_value, border_value, border_value)
    warped = cv2.warpAffine(
        image,
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )
    return np.asarray(warped, dtype=np.uint8)


def prepare_paired_tensors(
    photo_rgb: NDArray[np.uint8],
    sketch_gray: NDArray[np.uint8],
    target_size: int = 256,
    augment: bool = False,
    jitter_margin: int = 20,
    flip_prob: float = 0.5,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """将配对 RGB 照片与单通道灰度素描同步增强并归一化为 [-1, 1] 张量。

    照片输出形状为 (3, H, W)，素描输出形状为 (1, H, W)。
    所有随机空间裁剪与水平翻转均严格使用同一次采样同时作用于照片和素描，且绝不对素描施加破坏纸面纯白底色的光度噪声。
    """
    if photo_rgb.ndim != 3 or photo_rgb.shape[2] != 3:
        raise ValueError(f"photo_rgb 须为 H×W×3 uint8 数组，实际形状: {photo_rgb.shape}")
    if sketch_gray.ndim != 2:
        raise ValueError(f"sketch_gray 须为 H×W 单通道 uint8 数组，实际形状: {sketch_gray.shape}")
    if photo_rgb.shape[:2] != sketch_gray.shape[:2]:
        raise ValueError("配对照片与素描的空间尺寸必须一致")

    generator = rng if rng is not None else np.random.default_rng()

    if augment and jitter_margin > 0:
        expanded = target_size + jitter_margin
        photo_work = cv2.resize(photo_rgb, (expanded, expanded), interpolation=cv2.INTER_LINEAR)
        sketch_work = cv2.resize(sketch_gray, (expanded, expanded), interpolation=cv2.INTER_LINEAR)
        top = int(generator.integers(0, jitter_margin + 1))
        left = int(generator.integers(0, jitter_margin + 1))
        photo_crop = photo_work[top : top + target_size, left : left + target_size]
        sketch_crop = sketch_work[top : top + target_size, left : left + target_size]
    else:
        photo_crop = cv2.resize(photo_rgb, (target_size, target_size), interpolation=cv2.INTER_AREA)
        sketch_crop = cv2.resize(sketch_gray, (target_size, target_size), interpolation=cv2.INTER_AREA)

    if augment and float(generator.random()) < flip_prob:
        photo_crop = np.ascontiguousarray(photo_crop[:, ::-1, :])
        sketch_crop = np.ascontiguousarray(sketch_crop[:, ::-1])

    photo_norm = photo_crop.astype(np.float32) / 127.5 - 1.0
    sketch_norm = sketch_crop.astype(np.float32) / 127.5 - 1.0

    photo_tensor = torch.from_numpy(np.ascontiguousarray(photo_norm.transpose(2, 0, 1)))
    sketch_tensor = torch.from_numpy(np.ascontiguousarray(sketch_norm[None, :, :]))
    return photo_tensor, sketch_tensor
