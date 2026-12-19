"""按同一份划分重载权重，输出逐人指标、灰度素描、二值线稿、SVG 和并排图。"""

import argparse
from collections.abc import Iterator, Sequence
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path
import statistics
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision.transforms.functional import to_pil_image, to_tensor

from face_sketch.config import ExperimentConfig, load_experiment_config
from face_sketch.data import SubjectPair
from face_sketch.data.cuhk import CuhkPairs, content_box, processed
from face_sketch.diffusion import REVISION, WEIGHTS, load_pipeline, portrait
from face_sketch.evaluation import denormalize_to_unit
from face_sketch.experiment import content_scores, load_generator, load_split
from face_sketch.postprocess import sketch_to_svg


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def data_digest(root: Path, pairs: Sequence[SubjectPair]) -> str:
    result = sha256()
    for pair in pairs:
        for source in (pair.photo_relpath, pair.sketch_relpath):
            result.update(bytes.fromhex(digest(processed(root, source))))
    return result.hexdigest()


def sample_name(route: str, seed: int | None, primary: int) -> str:
    return route if seed in (None, primary) else f"{route}_{seed}"


def clock(device: str) -> float:
    if device == "cuda":
        torch.cuda.synchronize()
    return perf_counter()


def trials(seed: int, extra: tuple[int, ...], photo: float, fusion: float,
           control: bool) -> Iterator[tuple[str, int, float]]:
    """种子只改变扩散噪声。主种子不重复，等强度对照不混入多样性组。"""
    if len(set(extra)) != len(extra) or (extra and seed not in extra):
        raise ValueError("多种子列表须互异且包含主种子")
    if control and photo == fusion:
        raise ValueError("融合已使用照片强度，无需另跑相同对照")
    for value in (seed, *(s for s in extra if s != seed)):
        for route in ("sd", "lora", "fusion"):
            yield route, value, fusion if route == "fusion" else photo
    if control:
        yield "fusion_equal", seed, photo


class Refinement:
    def __init__(self, cfg: ExperimentConfig, folder: Path, sha: str):
        from diffusers import DPMSolverMultistepScheduler

        run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        if (run.get("split_sha256") != sha or run["revision"] != REVISION
                or run.get("style", "cuhk") != "cuhk" or run["base"] != cfg.diffusion.base_model_id):
            raise ValueError("LoRA 的划分或底座与当前实验不符")
        self.cfg = cfg.diffusion
        self.pipe = load_pipeline(self.cfg)
        if self.pipe.safety_checker is None:
            raise ValueError("需要带过滤检查的 SD 底座")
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
        if result.nsfw_content_detected is None or len(result.nsfw_content_detected) != 1:
            raise RuntimeError("缺少单图过滤状态，停止输出")
        if result.nsfw_content_detected[0]:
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
    parser.add_argument("--multiseed", action="store_true", help="按配置补齐三路扩散的其余种子")
    parser.add_argument("--equal-strength-control", action="store_true", help="主种子额外比较同强度融合")
    parser.add_argument("--photo-strength", type=float, default=0.60)
    parser.add_argument("--fusion-strength", type=float)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    cfg = load_experiment_config(Path("configs/default.toml"))
    if (args.multiseed or args.equal_strength_control) and not args.lora:
        parser.error("多种子和等强度对照需要 --lora")
    if args.fusion_strength is None:
        args.fusion_strength = cfg.diffusion.fusion_strength
    if args.lora and (args.device != "cuda" or not all(
        1 / cfg.diffusion.num_inference_steps <= s <= 1 for s in (args.photo_strength, args.fusion_strength)
    )):
        parser.error("扩散需要 CUDA 且每项重绘强度须对应至少一个有效去噪步")
    extra = cfg.diffusion.diversity_seeds if args.multiseed else ()
    schedule = list(trials(args.seed, extra, args.photo_strength, args.fusion_strength, args.equal_strength_control))
    out: Path = args.out
    if out.exists():
        parser.error("请使用新实验目录")
    split, sha = load_split(cfg)
    if args.lora and (args.lora / "train_keys.txt").exists():
        keys = (args.lora / "train_keys.txt").read_text(encoding="utf-8").splitlines()
        if keys != [p.subject_id for p in split.train]:
            raise ValueError("CUHK LoRA 训练名单不匹配")
    pairs = split.val if args.split == "val" else split.test
    data = CuhkPairs(cfg, pairs, augment=False)
    start = clock(args.device)
    models = {name: load_generator(getattr(args, name), cfg, sha, name).to(args.device).eval()
              for name in ("cnn", "unet", "gan")}
    sd = Refinement(cfg, args.lora, sha) if args.lora else None
    load_seconds = clock(args.device)-start
    weights: dict = {name: digest(getattr(args, name)) for name in models}
    if sd:
        weights.update(lora=digest(args.lora / "pytorch_lora_weights.safetensors"), sd=WEIGHTS)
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
    attempts = []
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
        # 画师目标由 uint8 归一化而来，四舍五入还原原值；直接 to_pil_image 会向下截断。
        images = {"photo": photo.crop(box), "artist": Image.fromarray((target[0, 0]*255).round().byte().numpy())}
        images["photo"].save(folder / "photo.png")
        images["artist"].save(folder / "artist.png")
        metrics = {}

        def record(name: str, seed: int | None, strength: float | None, seconds: float,
                   image: Image.Image | None) -> None:
            stem = sample_name(name, seed, args.seed)
            if image is not None:
                image.save(folder / f"{stem}.png")
            attempts.append({"id": pair.subject_id, "route": name, "seed": seed, "strength": strength,
                             "seconds": seconds, "filtered": image is None,
                             "sha256": sha256(image.tobytes()).hexdigest() if image is not None else None})

        for name, model in models.items():
            start = clock(args.device)
            square = denormalize_to_unit(model(x[None].to(args.device)).cpu())
            seconds = clock(args.device)-start
            metrics[name] = content_scores(square[..., box[0]:box[2]], target)
            result = to_pil_image(square[0])
            if name == "gan":
                draft = result
            images[name] = result.crop(box)
            record(name, None, None, seconds, images[name])
        if sd:
            gray = photo.convert("L")
            for name, seed, strength in schedule:
                source = draft if name.startswith("fusion") else gray
                start = clock(args.device)
                result = sd.draw(source, strength, seed, lora=name != "sd")
                seconds = clock(args.device)-start
                main_sample = seed == args.seed and name in routes
                if result is None:
                    record(name, seed, strength, seconds, None)
                    if main_sample:
                        filtered.append({"id": pair.subject_id, "route": name})
                    continue
                image = result.resize((width, size), Image.Resampling.LANCZOS)
                record(name, seed, strength, seconds, image)
                if not main_sample:
                    continue
                result.save(folder / f"{name}_native.png")
                metrics[name] = content_scores(to_tensor(image)[None], target)
                images[name] = image
        for col, name in enumerate(routes):
            if name not in images:
                if i < 6:
                    draw.text((col * (width + 4) + 12, 32 + i * (size + 4) + size // 2), "Filtered", fill="gray")
                continue
            image = images[name]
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
    summary: dict = {
        **vars(args), "n": len(data), "split_sha256": sha, "means": means,
        "filtered": filtered, "common_means": summarize(True), "attempts": attempts,
        "seeds": list(extra or (args.seed,)), "weights": weights,
        "config_sha256": sha256(Path("configs/default.toml").read_text(encoding="utf-8").encode()).hexdigest(),
        "data_sha256": data_digest(cfg.paths.processed_data_dir, pairs), "torch": str(torch.__version__),
        "model_load_seconds": load_seconds,
        "params": {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()},
    }
    if args.device == "cuda":
        summary.update(gpu=torch.cuda.get_device_name(), peak_gib=torch.cuda.max_memory_allocated()/2**30)
    if sd:
        summary.update(steps=cfg.diffusion.num_inference_steps, guidance=cfg.diffusion.guidance_scale,
                       prompt=cfg.diffusion.prompt_template, scheduler=type(sd.pipe.scheduler).__name__,
                       revision=REVISION)
    (out / "summary.json").write_text(json.dumps(summary, default=str, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(means, indent=2))


if __name__ == "__main__":
    main()
