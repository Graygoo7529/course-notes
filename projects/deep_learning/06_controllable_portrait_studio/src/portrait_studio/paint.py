"""从已配准的验证照片创建新作。全局生成只调用一次，本地指令只生成待确认候选。"""

from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from . import media
from .assets import Canvas, SPLIT_HASH
from .commands import Request
from .parsing import PARSER_SHA, load_parser, locate_layers, parse
from .planning import Layer, apply
from .studio import Studio
from .validation import WEIGHTS, Pair, load_generator, portrait, validation_pairs


def validate_new(request: Request) -> None:
    if not request.style:
        raise ValueError("新作需要指定素描、水彩或漫画")
    layer = Layer()
    for plan in request.operations:
        if plan.base_revision != 0:
            raise ValueError("新作必须从底稿 V0 开始")
        if plan.action == "reset":
            raise ValueError("新作尚未修改背景")
        layer = apply(plan, layer, 480)


class Painter:
    """在一组验证照片上复用已校验模型，按次建立相互独立的画稿。"""

    def __init__(self, root: Path, parser: Path):
        self.generator = load_generator(root, "gan", "cuda")
        self.parser = load_parser(parser, "cuda")
        self.pipe = media.load_pipeline(root)

    @torch.inference_mode()
    def paint(self, pair: Pair, request: Request, out: Path) -> dict:
        validate_new(request)
        assert request.style is not None
        if out.exists():
            raise FileExistsError("换画风请使用新目录，旧作不会被覆盖")
        photo = portrait(pair.photo)
        draft = portrait(self.generator(pair.photo.cuda()))
        labels = parse(self.parser, photo)
        recipe, initial = media.composition(request.style, photo, draft, labels)
        image = media.generate(self.pipe, initial, recipe)
        if image is None:
            return {"filtered": True, "style": request.style, "frame": pair.subject}
        # 彩漫的黑色块会使混合稿漏掉较多头发。定位偏向照片，仍要求画稿暗部支持。
        mix = 0.30 if recipe.prompt == "comic" else 0.50
        hair, lock, background, info = locate_layers(self.parser, photo, image, labels, mix=mix)
        if not info["ready"]:
            hair = np.zeros_like(hair)
        source = {
            "frame_id": pair.subject, "split": "val", "split_sha256": SPLIT_HASH,
            "photo_sha256": pair.photo_sha256, "generator_sha256": WEIGHTS["gan"][1],
            "parser_sha256": PARSER_SHA, "region_source": "photo-mix-background-v2", "mix": mix,
            "medium": recipe.prompt, "style": request.style, "recipe": asdict(recipe),
            "adapter_sha256": media.ADAPTERS[recipe.adapter] if recipe.adapter else None,
            "composition_version": 1, "prompt": media.PROMPTS[recipe.prompt], "negative": media.NEGATIVE,
            "revision": media.REVISION, "seed": media.SEED, "steps": media.STEPS,
            "guidance": media.GUIDANCE, "strength": media.STRENGTH, "weight": media.WEIGHT,
            "usage": "local course research",
        }
        canvas = Canvas(np.array(image), hair, lock, source, background)
        out.parent.mkdir(parents=True, exist_ok=True)
        # 拒绝局部要求、校验失败或写盘中断时不把半成品目录发布成新作。
        with TemporaryDirectory(dir=out.parent) as tmp:
            studio = Studio.create(Path(tmp)/"work", canvas, min_strokes=0)
            overlay = canvas.base.copy()
            overlay[background] = [170, 201, 245]
            overlay[hair] = [43, 187, 155]
            overlay[lock] = [230, 55, 75]
            Image.fromarray(overlay).save(studio.root / "regions.png")
            pending = studio.preview_request(replace(request, style=None)) if request.operations else None
            studio.root.rename(out)
        return {"filtered": False, "frame": pair.subject, "style": request.style,
                "regions": info, "capacity": len(studio.bank), "pending": pending}


def paint_one(root: Path, parser: Path, subject: str, out: Path, request: Request) -> dict:
    validate_new(request)
    if out.exists():
        raise FileExistsError("请使用新作品目录")
    pair = next((p for p in validation_pairs(root) if p.subject == subject), None)
    if pair is None:
        raise ValueError("仅接受登记过的验证人物")
    return Painter(root, parser).paint(pair, request, out)
