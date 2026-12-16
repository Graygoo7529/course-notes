"""从同一 CUHK 初稿切换风格：原黑白对照、中性词只换 LoRA，或跨媒介成对开关 LoRA。"""

import argparse
import json
import math
from pathlib import Path

from diffusers import DPMSolverMultistepScheduler
from PIL import Image, ImageDraw, ImageFilter
import torch
from torchvision.transforms.functional import to_pil_image

from face_sketch.config import load_experiment_config
from face_sketch.data.cuhk import CuhkPairs
from face_sketch.data.styles import ARCHIVES, STYLE_KEYS
from face_sketch.diffusion import REVISION, load_pipeline, portrait
from face_sketch.evaluation import denormalize_to_unit
from face_sketch.experiment import load_generator, load_split
from face_sketch.media import (
    COLOR_MEDIA, STUDIO_NEGATIVE, image_digest, initial_key, reference_dir, render_plan, studio_initial,
)


def adapter_info(folder: Path, split_sha: str, reference_root: Path) -> tuple[str, str]:
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    style = run.get("style", "cuhk")
    if run["revision"] != REVISION:
        raise ValueError(f"不同底座版本：{folder}")
    if style == "cuhk":
        if run.get("split_sha256") != split_sha:
            raise ValueError(f"CUHK 划分不符：{folder}")
    elif style in COLOR_MEDIA:
        manifest = reference_root / style / "manifest.json"
        if run.get("source") != "sd15-text-to-image" or run.get("manifest_sha256") != image_digest(manifest):
            raise ValueError(f"彩稿清单不符：{folder}")
    elif style not in STYLE_KEYS or run.get("archive_sha256") != ARCHIVES[style.split("-")[0]][1]:
        raise ValueError(f"未知训练来源：{folder}")
    return style, image_digest(folder / "pytorch_lora_weights.safetensors")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gan", type=Path, required=True)
    parser.add_argument("--adapters", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strength", type=float, default=0.65)
    parser.add_argument("--mode", choices=("fixed", "neutral", "media", "studio"), default="fixed",
                        help="固定黑白提示 / 统一中性提示 / 分媒介提示 / 蓝底头像分媒介起稿")
    parser.add_argument("--photo-mix", type=float, default=0.0, help="所有列共用的初稿中，模糊彩照的混合比例")
    parser.add_argument("--weight", type=float, default=1.0, help="各适配器共用的 LoRA 权重")
    parser.add_argument("--cfg", type=float, help="文本引导强度，默认取配置文件")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()
    cfg = load_experiment_config(Path("configs/default.toml"))
    split, sha = load_split(cfg)
    steps = cfg.diffusion.num_inference_steps
    guidance = cfg.diffusion.guidance_scale if args.cfg is None else args.cfg
    if not 1 <= args.count <= len(split.val) or not 1 / steps <= args.strength <= 1:
        parser.error("请检查验证人数和有效重绘步数")
    if not 0 <= args.photo_mix <= 1 or not 0 < args.weight <= 2 or not math.isfinite(guidance) or guidance < 0:
        parser.error("彩照比例须在 [0,1]，LoRA 权重在 (0,2]，CFG 非负且有限")
    if args.mode == "studio" and args.photo_mix:
        parser.error("studio 自带分媒介起稿，不能同时指定 --photo-mix")

    adapters = {}
    for folder in args.adapters:
        name, digest = adapter_info(folder, sha, reference_dir(cfg))
        if name in adapters:
            parser.error(f"重复风格：{name}")
        adapters[name] = {"path": str(folder), "sha256": digest}
    try:
        plan = render_plan(list(adapters), args.mode)
    except ValueError as exc:
        parser.error(str(exc))
    gan = load_generator(args.gan, cfg, sha, "gan").cuda().eval()
    pipe = load_pipeline(cfg.diffusion)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    for name, info in adapters.items():
        pipe.load_lora_weights(info["path"], adapter_name=name, weight_name="pytorch_lora_weights.safetensors",
                               local_files_only=True)
    pipe.to("cuda")
    pairs = split.val[:args.count]
    data = CuhkPairs(cfg, pairs, augment=False)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=False)
    columns = ["Photo", "cGAN"]
    if args.photo_mix:
        columns.append("Initial")
    for item in plan:
        if args.mode == "studio" and item.adapter is None and item.medium in COLOR_MEDIA:
            columns.append(initial_key(item))
        columns.append(item.label)
    negative = STUDIO_NEGATIVE if args.mode == "studio" else None
    board = Image.new("RGB", (244 * len(columns), 36 + 304 * len(pairs)), "white")
    draw = ImageDraw.Draw(board)
    for col, name in enumerate(columns):
        draw.text((244 * col + 10, 6), name, font_size=19, fill="black")

    filtered = []
    for i, pair in enumerate(pairs):
        x, _ = data[i]
        draft = gan(x[None].cuda())[0].cpu()
        photo = portrait(to_pil_image(denormalize_to_unit(x)))
        initial = portrait(to_pil_image(denormalize_to_unit(draft)))
        images = {"Photo": photo, "cGAN": initial}
        if args.photo_mix:
            initial = Image.blend(initial, photo.filter(ImageFilter.GaussianBlur(3)), args.photo_mix)
            images["Initial"] = initial
        for item in plan:
            if args.mode == "studio":
                key = initial_key(item)
                if key not in images:
                    images[key] = studio_initial(photo, images["cGAN"], item.medium, args.seed)
                initial = images[key]
            if item.adapter is None:
                pipe.disable_lora()
            else:
                pipe.enable_lora()
                pipe.set_adapters([item.adapter], adapter_weights=[args.weight])
            result = pipe(
                image=initial, prompt=item.prompt, negative_prompt=negative, strength=args.strength,
                generator=torch.Generator(device="cuda").manual_seed(args.seed),
                num_inference_steps=steps, guidance_scale=guidance,
            )
            if result.nsfw_content_detected and result.nsfw_content_detected[0]:
                filtered.append({"id": pair.subject_id, "style": item.label})
                continue
            images[item.label] = result.images[0]
        folder = out / pair.subject_id
        folder.mkdir()
        for col, name in enumerate(columns):
            pos = (244 * col, 36 + 304 * i)
            if name in images:
                images[name].save(folder / f"{name}.png")
                board.paste(images[name].resize((240, 300), Image.Resampling.LANCZOS), pos)
            else:
                draw.text(pos, "Filtered", fill="gray")
        print(i + 1, pair.subject_id, list(images), flush=True)
    board.save(out / "comparison.png")
    record = {
        "revision": REVISION, "adapters": adapters, "gan": str(args.gan), "split_sha256": sha,
        "ids": [p.subject_id for p in pairs], "seed": args.seed, "strength": args.strength,
        "mode": args.mode, "photo_mix": args.photo_mix, "weight": args.weight, "guidance_scale": guidance,
        "prompt": plan[0].prompt if args.mode in ("fixed", "neutral") else None,
        "negative_prompt": negative, "renders": [vars(item) for item in plan],
        "steps": steps, "scheduler": type(pipe.scheduler).__name__, "filtered": filtered,
    }
    (out / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    if args.mode == "studio":
        template = Path(__file__).with_name("style_gallery.html").read_text(encoding="utf-8")
        payload = json.dumps(record).replace("<", r"\u003c")
        (out / "index.html").write_text(template.replace("__RUN_JSON__", payload), encoding="utf-8")


if __name__ == "__main__":
    main()
