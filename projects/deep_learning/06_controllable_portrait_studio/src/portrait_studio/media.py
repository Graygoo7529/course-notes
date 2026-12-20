"""05 的 studio 起稿与本地 SD 1.5。单进程串行切换，不读取旧成图。"""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import torch

from .art import Direction, color_pair
from .assets import ADAPTER_HASH
from .validation import SIZE, checked, local


REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
SD_FILES = {
    "unet/diffusion_pytorch_model.fp16.safetensors": "c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21",
    "vae/diffusion_pytorch_model.fp16.safetensors": "4fbcf0ebe55a0984f5a5e00d8c4521d52359af7229bb4d81890039d2aa16dd7c",
    "text_encoder/model.fp16.safetensors": "77795e2023adcf39bc29a884661950380bd093cf0750a966d473d1718dc9ef4e",
    "safety_checker/model.fp16.safetensors": "08902f19b1cfebd7c989f152fc0507bef6898c706a91d666509383122324b511",
}
SD_CONFIG = "55323c5c941e7736c7afe622c0c41fe631654ca8e716f44bddb7c6d1c4867639"
ADAPTERS = {
    "fs2k-1": ADAPTER_HASH,
    "watercolor": "73e3e9c9950a115a46eb664e931b93e2e7bc9b99ba0d7269cf8b381f5022d196",
    "comic": "a0a652ac3f3b2fcfe7b2eed2063e970596c0020c99c665fd4e81e5359c9a5922",
    "fs2k-0": "162cdfe49d86d5f707e0bfe78a74d09f6e27ad35462e31421ae621c70277e295",
    "fs2k-2": "cae8425356b110a5aae07ac95d920c886584e3a3fa6df9a2da0c43c547d7a755",
}
TRAINING = {  # 训练记录和 train_keys.txt 的 LF 规范化组合摘要
    "fs2k-1": "4045a4e9c2ef418f3ac1d0a97a8fe7341324d2c1773ef6b2a5b31dae916ee770",
    "watercolor": "af879c0caea13f2bb5ae326bf71ba97dc8fe286012de544c792a67a84b66510e",
    "comic": "0b166d98b1233024a4eff32f8a456b0a7eab5367556a63c64dd16a239d337b23",
    "fs2k-0": "f010c46a357075517541daa681b42db99373411dae037a9fed31f8718b502691",
    "fs2k-2": "b484ef137b16d7f740eb49fb1b9f3e39dfb19ff92960f6da0576f1ec47535f39",
}
PROMPTS = {
    "neutral": "a portrait of a person, head and shoulders, front view",
    "pencil": "a black and white hand drawn portrait, expressive strokes, clean white paper background",
    "watercolor": ("a delicate watercolor portrait of an adult, kind expression, natural face, front view, "
                   "translucent washes, warm skin tones, turquoise and coral paint, loose brush marks, "
                   "wet edges and splashes on white paper"),
    "comic": ("a vintage pop art color comic book portrait of an adult, kind expression, natural face, "
              "front view, bold black ink outlines, flat saturated colors, dramatic cel shading, "
              "halftone dots, vibrant yellow and red background"),
}
NEGATIVE = "makeup, lipstick, angry, blurry, deformed, distorted eyes, writing, words, photo"
SEED, STEPS, STRENGTH, GUIDANCE, WEIGHT = 42, 30, 0.60, 6.0, 0.85


def _adapter(root: Path, name: str) -> Path:
    group = "fs2k-extended" if name.startswith("fs2k-") else "media"
    folder = Path("outputs") / group / name
    run, keys = [local(root, folder / f).read_text(encoding="utf-8") for f in ("run.json", "train_keys.txt")]
    if sha256((run + keys).encode()).hexdigest() != TRAINING[name]:
        raise ValueError(f"{name} 训练记录与清单不符")
    record = json.loads(run)
    if record["revision"] != REVISION or record["style"] != name:
        raise ValueError("适配器与底座不匹配")
    if group == "media":
        checked(root, f"data/processed/sd15-portraits/{name}/manifest.json", record["manifest_sha256"])
    return checked(root, folder / "pytorch_lora_weights.safetensors", ADAPTERS[name])


def load_pipeline(root: Path):
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionImg2ImgPipeline

    base = local(root, "checkpoints/sd15")
    for filename, digest in SD_FILES.items():
        checked(base, filename, digest)
    h = sha256()
    for path in sorted(base.rglob("*"), key=lambda v: v.as_posix()):
        if not path.is_file():
            continue
        key = path.relative_to(base).as_posix()
        if key not in SD_FILES:
            h.update(key.encode() + b"\0" + local(base, key).read_bytes().replace(b"\r\n", b"\n") + b"\0")
    if h.hexdigest() != SD_CONFIG:
        raise ValueError("SD 1.5 配置、分词器或文件集不符")
    paths = {name: _adapter(root, name) for name in ADAPTERS}
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        str(base), variant="fp16", dtype=torch.float16, local_files_only=True, use_safetensors=True,
    )
    if pipe.safety_checker is None:
        raise ValueError("缺少 SD 安全检查器")
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    for name, path in paths.items():
        pipe.load_lora_weights(str(path.parent), adapter_name=name, weight_name=path.name, local_files_only=True)
    pipe.disable_lora()
    return pipe.to("cuda")


def _comic_paper(x: np.ndarray, y: np.ndarray, texture: str | None) -> np.ndarray:
    """先设计背景图形，再铺两色；纹理固定在画布上。"""
    if texture == "dots":
        # 错行的网点从左上到右下逐渐放大，给扩散保留可辨识的中尺度节奏。
        dx, dy = (x+10*(y//20 % 2)) % 20-10, y % 20-10
        return dx*dx+dy*dy > (3+6*(x+y)/sum(SIZE))**2
    if texture == "rays":
        return np.cos(16*np.arctan2(y-0.48*SIZE[1], x-0.5*SIZE[0])) > -0.2
    return (y + x*0.75) % 140 < 65


def _sketch_texture(draft: Image.Image, texture: str) -> Image.Image:
    """按原结构稿的明暗分配颗粒或交叉排线，纸白不加墨。"""
    gray = np.asarray(draft.convert("L"), dtype=float)
    shade = np.clip((245-gray)/150, 0, 1)
    if texture == "hatch":
        y, x = np.indices(gray.shape)
        marks = 48*((x+0.7*y) % 7 < 2) + 38*((x-0.9*y) % 9 < 2)*(shade > 0.48)
        gray -= marks*np.sqrt(shade)
    else:
        noise = np.random.default_rng(SEED).normal(0, 24, gray.shape)
        gray += (noise-25)*shade
    return Image.fromarray(gray.clip(0, 255).astype(np.uint8)).convert("RGB")


def _adjust(image: Image.Image, labels: np.ndarray, direction: Direction) -> Image.Image:
    """独立调整人物反差与细节、全画色彩和背景分量，不改动原照片或后续编辑掩膜。"""
    if not (direction.chroma or direction.contrast or direction.detail or direction.focus == "portrait"):
        return image
    mask = Image.fromarray((labels != 0).astype(np.uint8)*255).filter(ImageFilter.GaussianBlur(2))
    fg = np.asarray(mask, dtype=np.float32)[:, :, None]/255
    rgb = np.asarray(image, dtype=np.float32)
    if direction.detail:
        blur = np.asarray(image.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32)
        rgb = rgb + fg*(rgb-blur)*(-0.9 if direction.detail == "soft" else 1.15)
    if direction.contrast:
        rgb = rgb + fg*(rgb-150)*(-0.27 if direction.contrast == "soft" else 0.30)
    if direction.chroma:
        gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        rgb = rgb + (rgb-gray[:, :, None])*(-0.57 if direction.chroma == "muted" else 0.45)
    if direction.focus == "portrait":
        rgb = rgb + (1-fg)*0.60*(255-rgb)
    return Image.fromarray(np.rint(rgb).clip(0, 255).astype(np.uint8))


def color_initial(photo: Image.Image, draft: Image.Image, medium: str, *,
                  background: np.ndarray | None = None, direction: Direction | None = None) -> Image.Image:
    """改变扩散初值。仅无设计的历史验证配方沿用 05 蓝底规则。"""
    import cv2

    rgb = np.asarray(photo, dtype=np.float32)
    gray = np.asarray(draft.convert("L"), dtype=np.float32)[:, :, None] / 255
    if background is None:
        if direction:
            raise ValueError("配色设计需要语义背景")
        bg = np.clip((rgb[:, :, 2] - rgb[:, :, 0] - 13) / 44, 0, 1)[:, :, None]
    else:
        mask = Image.fromarray(background.astype(np.uint8)*255).filter(ImageFilter.GaussianBlur(2))
        bg = np.asarray(mask, dtype=np.float32)[:, :, None]/255
    smooth = cv2.bilateralFilter(rgb, 9, 32, 6)
    tone = (0.72*smooth + 0.28*255*gray - 132)*1.15 + 132
    tone *= np.clip(gray + 0.20, 0.7, 1)
    w, h = photo.size
    y, x = np.indices((h, w))
    palette = direction.palette if direction else None
    coverage = direction.paper if direction else None
    texture = direction.texture if direction else None
    # 留白时保留一处有色圆面，不用整体提亮代替减少落色范围。
    radius = ((x/w-0.36)**2 + ((y/h-0.38)*h/w)**2)**0.5
    if medium == "comic":
        pattern = _comic_paper(x, y, texture)[:, :, None]
        colors = {
            None: ([255, 175, 23], [255, 193, 34]),
            "warm": ([224, 63, 32], [255, 153, 31]),
            "cool": ([27, 85, 166], [25, 186, 194]),
        }
        pair = color_pair(palette) if palette and palette not in colors else colors[palette]
        paper = np.where(pattern, *pair)
        if coverage == "open":
            paper = np.where((radius < 0.40)[:, :, None], paper, 255)
        edges = cv2.Canny(smooth.astype(np.uint8), 55, 100)
        if background is not None:
            edges = edges*(~background)
        result = ((1 - bg)*tone + bg*paper)*(1 - edges[:, :, None]/400)
    elif medium == "watercolor":
        rng = np.random.default_rng(SEED)
        field = np.zeros((h, w), dtype=np.float32)
        for scale, weight in ((1, 0.65), (3, 0.25), (9, 0.10)):
            noise = rng.standard_normal((10*scale, 8*scale)).astype(np.float32)
            field += weight*cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
        warm = np.clip(x/w + field*0.32, 0, 1)[:, :, None]
        pigments = {
            None: ([12, 145, 182], [245, 87, 60]),
            "warm": ([249, 158, 26], [199, 45, 39]),
            "cool": ([40, 74, 173], [12, 163, 156]),
        }
        left, right = color_pair(palette) if palette and palette not in pigments else pigments[palette]
        pigment = (1 - warm)*left + warm*right
        wash = np.clip(0.24 + field*0.65, 0, 0.95)[:, :, None]
        amount = wash
        if coverage == "open":
            amount = wash*np.clip((0.54-radius)*7, 0, 1)[:, :, None]
        elif coverage == "full":
            amount = 0.46 + 0.54*wash
        if texture == "wet":
            # 低频水痕和积色边缘；保留原来的留白边界。
            pooled = cv2.GaussianBlur(amount[:, :, 0], (0, 0), 7)[:, :, None]
            amount = np.clip(pooled + 1.8*np.abs(amount-pooled), 0, 1)
        elif texture == "dry":
            fibers = rng.standard_normal((h//2, w//9)).astype(np.float32)
            gaps = cv2.resize(fibers, (w, h), interpolation=cv2.INTER_CUBIC) > 0.64
            amount = amount * (1 - 0.90*gaps[:, :, None])
        paper = 255 - amount*(255 - pigment)
        surface = np.clip(tone*1.15 + 8, 0, 255)
        tint = np.clip(1 - gray, 0, 1)*(0.2 + wash*0.55)
        result = bg*paper + (1 - bg)*((1 - tint)*surface + tint*pigment)
    else:
        raise ValueError("未知彩色媒介")
    return Image.fromarray(result.clip(0, 255).astype(np.uint8))


@dataclass(frozen=True)
class Recipe:
    initial: str
    prompt: str
    adapter: str | None


def composition(style: str, photo: Image.Image, draft: Image.Image,
                labels: np.ndarray, *, semantic: bool = False,
                direction: Direction | None = None) -> tuple[Recipe, Image.Image]:
    """保留 09、22 的原有路径；所有新设计均作用于扩散前的画稿。"""
    if direction:
        direction.validate(style)
    name = {"pencil": "fs2k-1", "soft": "fs2k-2", "watercolor": "watercolor",
            "wash": "watercolor", "comic": "comic", "bold": "comic"}[style]
    recipe = recipes(False)[name]
    if recipe.initial == "gan":
        if not direction:
            return recipe, draft
        initial = _sketch_texture(draft, direction.texture) if direction.texture else draft
        return recipe, _adjust(initial, labels, direction)
    background = labels == 0 if semantic or direction else None
    initial = color_initial(photo, draft, recipe.initial, background=background, direction=direction)
    if style == "wash":
        # 保留纸面白色，只压低人物附近的起稿亮度，避免扩散后面部大片接近纸白。
        head = Image.fromarray(((labels > 0) & (labels <= 15)).astype(np.uint8)*255)
        w = np.asarray(head.filter(ImageFilter.GaussianBlur(12)), dtype=float)[:, :, None]/255
        pixels = np.asarray(initial, dtype=float)*(1 - 0.115*w) + [4, 0, -2]*w
        initial = Image.fromarray(pixels.clip(0, 255).astype(np.uint8))
    elif style == "bold":
        pixels = (np.asarray(initial, dtype=float) - 128)*1.13 + 128
        initial = Image.fromarray(pixels.clip(0, 255).astype(np.uint8))
    return recipe, _adjust(initial, labels, direction) if direction else initial


def recipes(factorial: bool) -> dict[str, Recipe]:
    """因素实验共用灰稿+中性词+无适配器这一格，结果文件名不由用户文本指定。"""
    items = {"SD-pencil": Recipe("gan", "pencil", None)}
    for name in ADAPTERS:
        if name.startswith("fs2k-"):
            items[name] = Recipe("gan", "pencil", name)
        else:
            items[f"SD-{name}"] = Recipe(name, name, None)
            items[name] = Recipe(name, name, name)
    if factorial:
        for medium in ("watercolor", "comic"):
            for initial in ("gan", medium):
                for prompt in ("neutral", medium):
                    for adapter in (None, medium):
                        item = Recipe(initial, prompt, adapter)
                        if item not in items.values():
                            items[f"{initial}-{prompt}-{adapter or 'off'}"] = item
    items["return-pencil"] = items["fs2k-1"]
    return items


def prompt_for(recipe: Recipe, direction: Direction | None) -> str:
    # 去掉与新色板冲突的固定配色，四组对照共用同一句英文，不把用户原话交给扩散器。
    prompt = PROMPTS[recipe.prompt]
    if direction and direction.palette:
        return prompt.replace("turquoise and coral paint", "pigments").replace(
            "vibrant yellow and red background", "graphic background")
    return prompt


@torch.inference_mode()
def generate(pipe, initial: Image.Image, recipe: Recipe, *, direction: Direction | None = None,
             strength: float = STRENGTH, weight: float = WEIGHT, seed: int = SEED) -> Image.Image | None:
    """每次重置种子、显式选择适配器，失败或被过滤也不能泄漏上一次风格。"""
    if initial.mode != "RGB" or initial.size != SIZE:
        raise ValueError("起稿尺寸或颜色模式不符")
    if recipe.adapter is not None and recipe.adapter not in ADAPTERS:
        raise ValueError("未登记的适配器")
    try:
        if recipe.adapter is None:
            pipe.disable_lora()
        else:
            pipe.enable_lora()
            pipe.set_adapters([recipe.adapter], adapter_weights=[weight])
        result = pipe(image=initial, prompt=prompt_for(recipe, direction), negative_prompt=NEGATIVE,
                      strength=strength, num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                      generator=torch.Generator(device=pipe.device).manual_seed(seed))
        if not result.nsfw_content_detected or len(result.nsfw_content_detected) != 1:
            raise ValueError("缺少生成结果的过滤状态")
        if result.nsfw_content_detected[0]:
            return None
        image = result.images[0]
        if image.size != SIZE or image.mode != "RGB":
            raise ValueError("生成图不符合 4:5 RGB 契约")
        return image
    finally:
        pipe.disable_lora()
