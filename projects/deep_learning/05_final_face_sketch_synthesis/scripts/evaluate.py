"""按同一份划分重载权重，输出逐人指标、灰度素描、二值线稿、SVG 和并排图。"""

import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision.transforms.functional import to_pil_image, to_tensor

from face_sketch.config import ExperimentConfig, load_experiment_config
from face_sketch.data.cuhk import CuhkPairs, content_box
from face_sketch.diffusion import REVISION, load_pipeline, portrait
from face_sketch.evaluation import denormalize_to_unit
from face_sketch.experiment import content_scores, load_generator, load_split
from face_sketch.postprocess import sketch_to_svg


class Refinement:
    def __init__(self, cfg: ExperimentConfig, folder: Path, sha: str):
        from diffusers import DPMSolverMultistepScheduler

        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        if run.get("split_sha256") != sha or run["revision"] != REVISION:
            raise ValueError("LoRA 的划分或底座与当前实验不符")
        self.cfg = cfg.diffusion
        self.pipe = load_pipeline(self.cfg)
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.load_lora_weights(str(folder), weight_name="pytorch_lora_weights.safetensors", local_files_only=True)
        self.pipe.to("cuda")

    def draw(self, image: Image.Image, strength: float, seed: int, *, lora: bool) -> Image.Image | None:
        if lora:
            self.pipe.enable_lora()
        else:
            self.pipe.disable_lora()
        result = self.pipe(
            prompt=self.cfg.prompt_template, image=portrait(image), strength=strength,
            generator=torch.Generator(device="cuda").manual_seed(seed),
            num_inference_steps=self.cfg.num_inference_steps, guidance_scale=self.cfg.guidance_scale,
        )
        if result.nsfw_content_detected and result.nsfw_content_detected[0]:
            return None
        return result.images[0].convert("L")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for model in ("cnn", "unet", "gan"):
        parser.add_argument(f"--{model}", required=True, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lora", type=Path, help="指定 LoRA 目录时同时运行 SD、SD-LoRA 和融合")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--photo-strength", type=float, default=0.60)
    parser.add_argument("--fusion-strength", type=float)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    cfg = load_experiment_config(Path("configs/default.toml"))
    if args.fusion_strength is None:
        args.fusion_strength = cfg.diffusion.fusion_strength
    if args.lora and (args.device != "cuda" or not all(
        1 / cfg.diffusion.num_inference_steps <= s <= 1 for s in (args.photo_strength, args.fusion_strength)
    )):
        parser.error("扩散需要 CUDA 且每项重绘强度须对应至少一个有效去噪步")
    split, sha = load_split(cfg)
    pairs = split.val if args.split == "val" else split.test
    data = CuhkPairs(cfg, pairs, augment=False)
    models = {name: load_generator(getattr(args, name), cfg, sha, name).to(args.device).eval()
              for name in ("cnn", "unet", "gan")}
    sd = Refinement(cfg, args.lora, sha) if args.lora else None
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=False)
    size = cfg.data.image_size
    box = content_box(size)
    width = box[2] - box[0]
    labels = ["Photo", "Artist", "CNN", "U-Net", "cGAN"]
    if sd:
        labels.extend(["SD", "SD-LoRA", "Fusion"])
    board = Image.new("RGB", (len(labels) * (width + 4), 32 + min(len(data), 6) * (size + 4)), "white")
    draw = ImageDraw.Draw(board)
    for col, label in enumerate(labels):
        draw.text((col * (width + 4) + 6, 6), label, fill="black", font_size=16)

    rows = []
    filtered = []
    routes = ["photo", "artist", *models]
    if sd:
        routes.extend(["sd", "lora", "fusion"])
    for i, pair in enumerate(pairs):
        x, y = data[i]
        photo = to_pil_image(denormalize_to_unit(x))
        target = denormalize_to_unit(y[None, ..., box[0]:box[2]])
        folder = out / pair.subject_id
        folder.mkdir()
        images = {"photo": photo.crop(box), "artist": to_pil_image(target[0])}
        metrics = {}
        for name, model in models.items():
            square = denormalize_to_unit(model(x[None].to(args.device)).cpu())
            metrics[name] = content_scores(square[..., box[0]:box[2]], target)
            result = to_pil_image(square[0])
            if name == "gan":
                draft = result
            images[name] = result.crop(box)
        if sd:
            gray = photo.convert("L")
            for name, source, strength in (("sd", gray, args.photo_strength), ("lora", gray, args.photo_strength),
                                            ("fusion", draft, args.fusion_strength)):
                result = sd.draw(source, strength, args.seed, lora=name != "sd")
                if result is None:
                    filtered.append({"id": pair.subject_id, "route": name})
                    continue
                result.save(folder / f"{name}_native.png")
                image = result.resize((width, size), Image.Resampling.LANCZOS)
                metrics[name] = content_scores(to_tensor(image)[None], target)
                images[name] = image
        for col, name in enumerate(routes):
            if name not in images:
                if i < 6:
                    draw.text((col * (width + 4) + 12, 32 + i * (size + 4) + size // 2), "Filtered", fill="gray")
                continue
            image = images[name]
            image.save(folder / f"{name}.png")
            if i < 6:
                board.paste(image, (col * (width + 4), 32 + i * (size + 4)))
            if name in metrics:
                vector = sketch_to_svg(np.array(image), cfg.vectorize)
                vector.save(folder / f"{name}_binary.png", folder / f"{name}.svg")
                rows.append({"id": pair.subject_id, "route": name, **metrics[name]})
        print(f"{args.split} {i+1}/{len(pairs)} {pair.subject_id}", flush=True)
    board.save(out / "comparison.png")
    with (out / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # 分母逐路线报告；横向比较只取所有路线都有真实输出的交集。
    missing = {f["id"] for f in filtered}
    def summarize(common: bool) -> dict:
        means = {}
        for name in routes[2:]:
            valid = [r for r in rows if r["route"] == name and (not common or r["id"] not in missing)]
            scores = {k: statistics.mean(float(r[k]) for r in valid) for k in ("mae", "psnr", "ssim")} if valid else {}
            means[name] = {"n": len(valid), **scores}
        return means

    means = summarize(False)
    summary = {**vars(args), "n": len(data), "split_sha256": sha, "means": means,
               "filtered": filtered, "common_means": summarize(True)}
    if sd:
        summary.update(steps=cfg.diffusion.num_inference_steps, guidance=cfg.diffusion.guidance_scale,
                       prompt=cfg.diffusion.prompt_template, scheduler=type(sd.pipe.scheduler).__name__)
    (out / "summary.json").write_text(json.dumps(summary, default=str, indent=2), encoding="utf-8")
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    main()
