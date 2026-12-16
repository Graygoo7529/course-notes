"""跨媒介实验：独立于真实画师稿的本地 RGB 参考集。"""

from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .config import ExperimentConfig
from .data.styles import STYLE_PROMPT
from .diffusion import PORTRAIT_SIZE, REVISION


NEUTRAL_PROMPT = "a portrait of a person, head and shoulders, front view"
STUDIO_NEGATIVE = "makeup, lipstick, angry, blurry, deformed, distorted eyes, writing, words, photo"
COLOR_MEDIA = {
    "watercolor": ("a delicate watercolor portrait of a person, front view, translucent washes, warm skin tones, "
                   "turquoise and coral paint, loose brush marks, wet edges and splashes on white paper"),
    "comic": ("a vintage pop art color comic book portrait of a person, front view, bold black ink outlines, "
              "flat saturated colors, dramatic cel shading, halftone dots, vibrant yellow and red background"),
}
# 固定上面两组实验参考稿的人工筛选，不是通用质量检测。编号来自 prepare_media.py。
EXCLUDED_SEEDS = {
    "watercolor": {7810, 7812, 7829, 7831},  # 遮挡、闭眼或明显五官畸变
    "comic": {7828, 7833, 7836, 7838},  # 大幅裁脸或带封面文字
}


@dataclass(frozen=True)
class Render:
    label: str
    prompt: str
    adapter: str | None
    medium: str = "pencil"


def render_plan(styles: list[str], mode: str) -> list[Render]:
    """旧实验固定黑白提示；中性组只换权重；创作组给每种媒介保留同提示无 LoRA 对照。"""
    if mode == "fixed" and any(s in COLOR_MEDIA for s in styles):
        raise ValueError("彩色适配器请指定 --mode media、studio 或 neutral，避免固定黑白提示词")
    if mode in ("fixed", "neutral"):
        prompt = STYLE_PROMPT if mode == "fixed" else NEUTRAL_PROMPT
        return [Render("SD", prompt, None),
                *(Render(s, prompt, s, s if s in COLOR_MEDIA else "pencil") for s in styles)]
    if mode not in ("media", "studio"):
        raise ValueError(f"未知对照模式：{mode}")
    plan = []
    controls = set()
    for style in styles:
        medium = style if style in COLOR_MEDIA else "pencil"
        prompt = COLOR_MEDIA.get(medium, STYLE_PROMPT)
        if mode == "studio" and medium in COLOR_MEDIA:
            prompt = prompt.replace("a person", "an adult, kind expression, natural face")
        if medium not in controls:
            plan.append(Render(f"SD-{medium}", prompt, None, medium))
            controls.add(medium)
        plan.append(Render(style, prompt, style, medium))
    return plan


def initial_key(item: Render) -> str:
    return "cGAN" if item.medium == "pencil" else f"Initial-{item.medium}"


def studio_initial(photo: Image.Image, draft: Image.Image, medium: str, seed: int) -> Image.Image:
    """CUHK 蓝底裁剪照的创作起稿，非通用人像抠图。相同媒介的开关对照共用此输入。"""
    if medium == "pencil":
        return draft
    rgb = np.asarray(photo, dtype=np.float32)
    gray = np.asarray(draft.convert("L"), dtype=np.float32)[:, :, None] / 255
    blue = np.clip((rgb[:, :, 2] - rgb[:, :, 0] - 13) / 44, 0, 1)[:, :, None]
    smooth = cv2.bilateralFilter(rgb, 9, 32, 6)
    tone = (0.72 * smooth + 0.28 * 255 * gray - 132) * 1.15 + 132
    tone *= np.clip(gray + 0.20, 0.7, 1)
    w, h = photo.size
    y, x = np.indices((h, w))
    if medium == "comic":
        stripes = ((y + x * 0.75) % 140 < 65)[:, :, None]
        paper = np.where(stripes, [255, 175, 23], [255, 193, 34])
        edges = cv2.Canny(smooth.astype(np.uint8), 55, 100)
        result = ((1 - blue) * tone + blue * paper) * (1 - edges[:, :, None] / 400)
    elif medium == "watercolor":
        # 多尺度低频场模拟纸上色块；让少量颜料进入头发与暗部，保留脸部高光。
        rng = np.random.default_rng(seed)
        field = np.zeros((h, w), dtype=np.float32)
        for scale, weight in ((1, 0.65), (3, 0.25), (9, 0.10)):
            noise = rng.standard_normal((10 * scale, 8 * scale)).astype(np.float32)
            field += weight * cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
        warm = np.clip(x / w + field * 0.32, 0, 1)[:, :, None]
        pigment = (1 - warm) * [12, 145, 182] + warm * [245, 87, 60]
        wash = np.clip(0.24 + field * 0.65, 0, 0.95)[:, :, None]
        paper = 255 - wash * (255 - pigment)
        surface = np.clip(tone * 1.15 + 8, 0, 255)
        tint = np.clip(1 - gray, 0, 1) * (0.2 + wash * 0.55)
        result = blue * paper + (1 - blue) * ((1 - tint) * surface + tint * pigment)
    else:
        raise ValueError(f"未知媒介：{medium}")
    return Image.fromarray(result.clip(0, 255).astype(np.uint8))


def reference_dir(cfg: ExperimentConfig) -> Path:
    return cfg.paths.processed_data_dir.parent / "sd15-portraits"


def image_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def references(folder: Path, style: str) -> Iterator[tuple[str, Image.Image]]:
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (style not in COLOR_MEDIA or meta["style"] != style or meta["revision"] != REVISION
            or meta["source"] != "sd15-text-to-image" or meta["size"] != list(PORTRAIT_SIZE)):
        raise ValueError(f"彩稿来源、尺寸或媒介不符：{folder}")
    seen = set()
    for row in meta["images"]:
        seed = row["seed"]
        if type(seed) is not int or seed in seen:
            raise ValueError(f"非法或重复的参考稿编号：{seed}")
        seen.add(seed)
        if row.get("filtered") or seed in EXCLUDED_SEEDS[style]:
            continue
        path = folder / f"{seed}.png"
        if image_digest(path) != row["sha256"]:
            raise ValueError(f"彩稿校验失败：{path}")
        with Image.open(path) as image:
            if image.mode != "RGB" or image.size != PORTRAIT_SIZE:
                raise ValueError(f"需要 4:5 RGB 彩稿：{path}")
            yield str(seed), image.copy()
