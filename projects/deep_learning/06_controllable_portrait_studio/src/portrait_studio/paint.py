"""单帧解析和结构稿可复用。普通稿一次精修，眼周可选双强度。局部指令只生成待确认候选。"""

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from . import media
from .assets import Canvas, SPLIT_HASH
from .capture import Capture
from .commands import Request
from .parsing import PARSER_SHA, layer_masks, load_parser, parse
from .planning import Layer, apply
from .refinement import EYE_STRENGTH, eye_band, fuse_eyes, review_paper
from .studio import Studio
from .validation import WEIGHTS, Pair, load_generator, portrait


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


@dataclass(frozen=True)
class Prepared:
    photo: Image.Image
    draft: Image.Image
    labels: np.ndarray
    source: dict

    def compose(self, request: Request) -> tuple[media.Recipe, Image.Image]:
        validate_new(request)
        assert request.style is not None
        return media.composition(request.style, self.photo, self.draft, self.labels,
                                 semantic=self.source["split"] == "capture", direction=request.direction)


class Painter:
    """串行复用已校验模型，按次建立相互独立的画稿。"""

    def __init__(self, root: Path, parser: Path):
        self.generator = load_generator(root, "gan", "cuda")
        self.parser = load_parser(parser, "cuda")
        self.root = root
        self.pipe = None

    @torch.inference_mode()
    def prepare(self, frame: Pair | Capture) -> Prepared:
        if isinstance(frame, Pair):
            tensor = frame.photo
            photo = portrait(tensor)
            source = {"frame_id": frame.subject, "split": "val", "split_sha256": SPLIT_HASH,
                      "photo_sha256": frame.photo_sha256}
        else:
            photo, source = frame.image, frame.source
            tensor = frame.tensor()
        labels = parse(self.parser, photo)
        if isinstance(frame, Capture) and not all(np.any(labels == eye) for eye in (4, 5)):
            raise ValueError("未能核对双眼，请调整遮挡或光线后重拍")
        return Prepared(photo, portrait(self.generator(tensor.cuda())), labels, source)

    @torch.inference_mode()
    def paint(self, pair: Pair | Capture | Prepared, request: Request, out: Path, *, protect_structure: bool = False) -> dict:
        validate_new(request)
        if out.exists():
            raise FileExistsError("换画风请使用新目录，旧作不会被覆盖")
        prepared = pair if isinstance(pair, Prepared) else self.prepare(pair)
        photo, labels = prepared.photo, prepared.labels
        frame_id = prepared.source["frame_id"]
        recipe, initial = prepared.compose(request)
        if protect_structure and recipe.prompt != "pencil":
            raise ValueError("眼周双强度精修仅用于素描")
        band = eye_band(labels) if protect_structure else None
        if self.pipe is None:
            self.pipe = media.load_pipeline(self.root)
        image = media.generate(self.pipe, initial, recipe, direction=request.direction)
        if image is not None and band is not None:
            gentle = media.generate(self.pipe, initial, recipe, direction=request.direction, strength=EYE_STRENGTH)
            image = fuse_eyes(image, gentle, band) if gentle is not None else None
        if image is None:
            return {"filtered": True, "style": request.style, "frame": frame_id}
        # 彩漫的黑色块会使混合稿漏掉较多头发。定位偏向照片，仍要求画稿暗部支持。
        mix = 0.30 if recipe.prompt == "comic" else 0.50
        direct = parse(self.parser, image)
        mixed = parse(self.parser, Image.blend(photo, image, mix))
        hair, lock, background, info = layer_masks(image, labels, direct, mixed)
        extra = None
        d = request.direction
        if (recipe.prompt == "comic" and d and d.texture == "dots" and d.paper != "open"
                and d.palette and "配" in d.palette):
            candidate = review_paper(image, d, labels, mixed, direct, background, lock)
            if candidate.any():
                extra = candidate
                info["paper_candidate"] = int(extra.sum())
        if not info["ready"]:
            hair = np.zeros_like(hair)
        version, settings = (2 if prepared.source["split"] == "capture" else 1), None
        if request.direction:
            version, settings = request.direction.record()
        source = {
            **prepared.source, "generator_sha256": WEIGHTS["gan"][1],
            "parser_sha256": PARSER_SHA, "region_source": "photo-mix-background-v2", "mix": mix,
            "medium": recipe.prompt, "style": request.style, "recipe": asdict(recipe),
            "adapter_sha256": media.ADAPTERS[recipe.adapter] if recipe.adapter else None,
            "composition_version": version, "direction": settings,
            "prompt": media.prompt_for(recipe, request.direction), "negative": media.NEGATIVE,
            "revision": media.REVISION, "seed": media.SEED, "steps": media.STEPS,
            "guidance": media.GUIDANCE, "strength": media.STRENGTH, "weight": media.WEIGHT,
            "usage": "local course research",
        }
        if band is not None:
            source["eye_strength"] = EYE_STRENGTH
        canvas = Canvas(np.array(image), hair, lock, source, background, extra)
        out.parent.mkdir(parents=True, exist_ok=True)
        # 拒绝局部要求、校验失败或写盘中断时不把半成品目录发布成新作。
        with TemporaryDirectory(dir=out.parent) as tmp:
            studio = Studio.create(Path(tmp)/"work", canvas, min_strokes=0)
            overlay = canvas.base.copy()
            overlay[background] = [170, 201, 245]
            overlay[hair] = [43, 187, 155]
            overlay[lock] = [230, 55, 75]
            Image.fromarray(overlay).save(studio.root / "regions.png")
            pending = studio.preview_request(replace(request, style=None, direction=None)) if request.operations else None
            studio.root.rename(out)
        return {"filtered": False, "frame": frame_id, "style": request.style,
                "regions": info, "capacity": len(studio.bank), "pending": pending}
