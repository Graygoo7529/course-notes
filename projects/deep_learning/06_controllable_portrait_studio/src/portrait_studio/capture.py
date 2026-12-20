"""本地定格帧：只读用户指定的单张图片，不依赖配对素描或验证名单。"""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from .stroke_io import verify
from .validation import CONTENT, SIZE


YUNET = Path("checkpoints/yunet/face_detection_yunet_2023mar.onnx")
YUNET_SHA = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"


@dataclass(frozen=True)
class Capture:
    image: Image.Image
    source: dict

    def tensor(self) -> torch.Tensor:
        # 与配对生成器的 256 方图有效区一致；解析及彩稿保留 384×480 的细节。
        padded = Image.new("RGB", (256, 256), "white")
        padded.paste(self.image.resize((CONTENT[2]-CONTENT[0], 256), Image.Resampling.LANCZOS), CONTENT[:2])
        x = np.asarray(padded, dtype=np.float32)/127.5-1
        return torch.from_numpy(x).permute(2, 0, 1).contiguous()[None]


def alignment(eyes: np.ndarray) -> np.ndarray:
    """两个眼中心按图像从左到右映至 (142,242)、(242,242)，不做非等比拉伸。"""
    if eyes.shape != (2, 2) or not np.isfinite(eyes).all():
        raise ValueError("无法定位双眼，请正对镜头")
    dx, dy = eyes[1]-eyes[0]
    if dx < 32 or abs(dy) > 0.6*dx:
        raise ValueError("双眼过小或倾斜过大，请靠近并正对镜头")
    linear = np.array([[dx, dy], [-dy, dx]]) * (100 / (dx*dx+dy*dy))
    return np.column_stack((linear, [192, 242] - linear @ eyes.mean(axis=0)))


def capture(path: Path | bytes, detector: Path = YUNET) -> Capture:
    import cv2

    with Image.open(BytesIO(path) if isinstance(path, bytes) else path, formats=["JPEG", "PNG", "WEBP"]) as image:
        if (image.format not in ("JPEG", "PNG", "WEBP") or getattr(image, "is_animated", False)
                or image.width*image.height > 24_000_000 or min(image.size) < 128):
            raise ValueError("请用单张 JPG、PNG 或 WebP，短边至少 128 像素，最多 2400 万像素")
        oriented = ImageOps.exif_transpose(image)
        if "A" in oriented.getbands() or "transparency" in oriented.info:
            white = Image.new("RGBA", oriented.size, "white")
            oriented = Image.alpha_composite(white, oriented.convert("RGBA"))
        original = oriented.convert("RGB")
    verify(detector, YUNET_SHA)
    small = original.copy()
    small.thumbnail((960, 960))
    net = cv2.FaceDetectorYN.create(str(detector), "", small.size, 0.75)
    _, faces = net.detect(cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2BGR))
    if faces is None or len(faces) != 1:
        raise ValueError("请仅保留一张清晰正脸，当前未检测到人脸或有多张脸")
    # OpenCV 的像素中心坐标；合成缩放和旋转后只从原图重采样一次。
    affine = alignment(faces[0, 4:8].reshape(2, 2).astype(float))
    sx, sy = np.array(small.size) / original.size
    matrix = affine @ np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]])
    coverage = cv2.warpAffine(np.ones((original.height, original.width), np.uint8), matrix, SIZE,
                              flags=cv2.INTER_NEAREST)
    if coverage.mean() < 0.78 or not coverage[145:365, 100:284].all():
        raise ValueError("脸部过于靠边或过近，请退后并居中取景")
    pixels = cv2.warpAffine(np.asarray(original), matrix, SIZE, flags=cv2.INTER_CUBIC,
                            borderValue=(255, 255, 255))
    digest = sha256(pixels.tobytes()).hexdigest()
    return Capture(Image.fromarray(pixels), {
        "frame_id": "capture-"+digest[:16], "split": "capture", "aligned_rgb_sha256": digest,
        "detector_sha256": YUNET_SHA, "oriented_size": original.size, "to_canvas": matrix.tolist(),
        "coverage": float(coverage.mean()), "confidence": float(faces[0, -1]),
    })
