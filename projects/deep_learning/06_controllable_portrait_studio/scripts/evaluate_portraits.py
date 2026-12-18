"""M3/M4：验证集结构稿、选区与可选 E4 对照。只读登记资产，不读取 05 旧成图。"""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from portrait_studio import media
from portrait_studio.assets import Canvas, SPLIT_HASH
from portrait_studio.parsing import PARSER_SHA, load_parser, locate, parse
from portrait_studio.studio import Studio
from portrait_studio.validation import PAIRS_HASH, WEIGHTS, Pair, load_generator, portrait, scores, validation_pairs


def save(image: Image.Image, path: Path) -> str:
    image.save(path)
    return sha256(image.tobytes()).hexdigest()


def prepare(folder: Path, pair: Pair, photo: Image.Image, labels: np.ndarray,
            draft: Image.Image, style: str, parser) -> dict:
    """先检查选区。失败时只保留定位诊断，不建可编辑工程。"""
    hair, lock, info = locate(parser, photo, draft, labels)
    writable = hair & ~lock
    overlay = np.array(draft)
    overlay[writable] = [34, 188, 149]
    overlay[lock] = [220, 53, 78]
    save(Image.fromarray(overlay), folder / f"{style}-regions.png")
    if not info["ready"]:
        return info
    source = {
        "frame_id": pair.subject, "split": "val", "split_sha256": SPLIT_HASH,
        "photo_sha256": pair.photo_sha256, "route": style, "generator_sha256": WEIGHTS["gan"][1],
        "parser_sha256": PARSER_SHA, "region_source": "photo-mix-intersection-v1",
        "adapter_sha256": media.ADAPTERS.get(style), "usage": "local course research",
    }
    canvas = Canvas(np.array(draft), hair, lock, source)
    try:
        studio = Studio.create(folder / f"{style}-studio", canvas, min_strokes=180)
    except ValueError as exc:
        info.update(ready=False, reason=str(exc))
    else:
        info["capacity"] = len(studio.bank)
    return info


def appearance(image: Image.Image, foreground: np.ndarray) -> dict:
    """RGB 最大与最小通道之差，只表示颜色跨度，不能评价画风优劣或身份。"""
    span = np.ptp(np.asarray(image), axis=2)
    if not foreground.any():
        raise ValueError("照片前景为空")
    return {"span": float(span.mean()), "foreground_span": float(span[foreground].mean())}


@torch.inference_mode()
def run(root: Path, parser_weight: Path, out: Path, count: int, mode: str, device: str) -> None:
    if mode != "off" and device != "cuda":
        raise ValueError("彩色媒介与扩散验证使用 CUDA；CPU 请用 --media off")
    if out.exists():
        raise FileExistsError("请使用新输出目录，防止复用过期成图")
    pairs = validation_pairs(root)
    if not 1 <= count <= len(pairs):
        raise ValueError("只接受固定验证清单的前 1～19 人")
    parser = load_parser(parser_weight, device)
    models = {key: load_generator(root, key, device) for key in WEIGHTS}
    pipe = None if mode == "off" else media.load_pipeline(root)
    plan = media.recipes(mode == "factorial") if pipe is not None else {}
    report = {
        "split_sha256": SPLIT_HASH, "pairs_sha256": PAIRS_HASH, "weights": WEIGHTS,
        "parser_sha256": PARSER_SHA, "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "torch": torch.__version__, "media": mode, "requested": count, "subjects": [],
    }
    if pipe is not None:
        report["diffusion"] = {
            "revision": media.REVISION, "adapters": media.ADAPTERS, "scheduler": type(pipe.scheduler).__name__,
            "seed": media.SEED, "steps": media.STEPS, "guidance": media.GUIDANCE, "strength": media.STRENGTH,
            "weight": media.WEIGHT, "prompts": media.PROMPTS, "negative": media.NEGATIVE,
            "recipes": {k: asdict(v) for k, v in plan.items()},
        }
    out.mkdir(parents=True)
    for index, pair in enumerate(pairs[:count]):
        folder = out / pair.subject
        folder.mkdir()
        photo = portrait(pair.photo)
        labels = parse(parser, photo)
        Image.fromarray(labels).save(folder / "labels.png")
        hashes = {"Photo": save(photo, folder / "Photo.png")}
        row = {"id": pair.subject, "photo_sha256": pair.photo_sha256, "rgb_sha256": hashes,
               "scores": {}, "regions": {}, "renders": {}}
        x, target = pair.photo.to(device), pair.sketch.to(device)
        images = {}
        for route, net in models.items():
            prediction = net(x)
            row["scores"][route] = scores(prediction, target)
            images[route] = portrait(prediction)
            hashes[route] = save(images[route], folder / f"{route}.png")
        gan = images["gan"]
        row["regions"]["gan"] = prepare(folder, pair, photo, labels, gan, "gan", parser)
        if pipe is not None:
            # 首四人做画种实验；其余人只生成 FS2K-1 素描，用于跨人物区域定位。
            active = plan if index < 4 else {"fs2k-1": plan["fs2k-1"]}
            for key, recipe in active.items():
                if recipe.initial not in images:
                    initial = media.color_initial(photo, gan, recipe.initial)
                    images[recipe.initial] = initial
                    save(initial, folder / f"initial-{recipe.initial}.png")
                torch.cuda.synchronize()
                start = perf_counter()
                image = media.generate(pipe, images[recipe.initial], recipe)
                torch.cuda.synchronize()
                render = {"seconds": perf_counter() - start, "filtered": image is None}
                row["renders"][key] = render
                if image is None:
                    continue
                hashes[key] = save(image, folder / f"{key}.png")
                render.update(appearance(image, (labels > 0) & (labels <= 15)))
                if key == "fs2k-1":
                    row["regions"][key] = prepare(folder, pair, photo, labels, image, key, parser)
            if "return-pencil" in active:
                row["return_exact"] = ("fs2k-1" in hashes and hashes.get("return-pencil") == hashes["fs2k-1"])
                if not row["return_exact"] and {"fs2k-1", "return-pencil"} <= hashes.keys():
                    raise ValueError("切换适配器后未能还原同种子素描")
        report["subjects"].append(row)
        print(pair.subject, list(row["regions"]), "filtered:",
              [k for k, r in row["renders"].items() if r["filtered"]], flush=True)
        temp = out / "run.tmp"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(out / "run.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--baseline", type=Path, required=True, help="05 的验证数据、权重与训练清单根目录")
    cli.add_argument("--parser", type=Path, required=True, help="04 的 models/unet/model.pth")
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--count", type=int, default=19)
    cli.add_argument("--media", choices=("off", "studio", "factorial"), default="off")
    args = cli.parse_args()
    run(args.baseline, args.parser, args.out, args.count, args.media, args.device)
