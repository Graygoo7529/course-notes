"""用训练集画师素描或独立的合成彩稿拟合 SD 1.5 风格 LoRA；照片不作为微调条件。"""

import argparse
from collections.abc import Iterator
import csv
import json
import math
from pathlib import Path
import time

from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, get_peft_model_state_dict
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_tensor

from face_sketch.config import ExperimentConfig, load_experiment_config
from face_sketch.data import SplitManifest
from face_sketch.data.cuhk import processed
from face_sketch.data.styles import ARCHIVES, STYLE_KEYS, STYLE_PROMPT, STYLE_SIZE, training_sketches
from face_sketch.diffusion import PORTRAIT_SIZE, REVISION, load_pipeline, portrait, warm_start
from face_sketch.experiment import load_split
from face_sketch.media import COLOR_MEDIA, NEUTRAL_PROMPT, image_digest, reference_dir, references


def cuhk_sketches(cfg: ExperimentConfig, split: SplitManifest) -> Iterator[tuple[str, Image.Image]]:
    for pair in split.train:
        with Image.open(processed(cfg.paths.processed_data_dir, pair.sketch_relpath)) as image:
            yield pair.subject_id, portrait(image)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, help="本次新训练的步数，不含初始权重已有步数")
    parser.add_argument("--init", type=Path, help="含 run.json 和 train_keys.txt 的同风格目录，仅加载权重，重建 AdamW")
    parser.add_argument("--save-every", type=int, help="每 N 步另存可独立加载的中间适配器")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--style", choices=("cuhk", *STYLE_KEYS, *COLOR_MEDIA), default="cuhk",
                        help="FS2K 后缀为原始 style 标签；水彩和彩漫先运行 prepare_media.py")
    args = parser.parse_args()
    cfg = load_experiment_config(Path("configs/default.toml"))
    d = cfg.diffusion
    steps = d.train_steps if args.steps is None else args.steps
    lr = d.learning_rate if args.learning_rate is None else args.learning_rate
    if not math.isfinite(lr) or lr <= 0 or (args.save_every is not None and args.save_every < 1):
        parser.error("学习率与保存间隔必须为正")
    if steps < 1 or args.batch_size < 1:
        parser.error("steps 和 batch-size 必须为正")
    if d.lora_alpha != d.lora_rank:
        parser.error("本实验导出 Diffusers 默认缩放的适配器，要求 alpha=rank")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("微调需要支持 BF16 的 CUDA 显卡")
    if args.style == "cuhk":
        split, sha = load_split(cfg)
        source = {"split_sha256": sha}
        sketches = cuhk_sketches(cfg, split)
        prompt = d.prompt_template
    elif args.style in COLOR_MEDIA:
        folder = reference_dir(cfg) / args.style
        source = {"source": "sd15-text-to-image", "manifest_sha256": image_digest(folder / "manifest.json")}
        sketches = references(folder, args.style)
        prompt = NEUTRAL_PROMPT
    else:
        name, digest = ARCHIVES[args.style.split("-")[0]]
        source = {"archive": name, "archive_sha256": digest}
        sketches = training_sketches(cfg.paths.shared_datasets_root, args.style)
        prompt = STYLE_PROMPT
    size = STYLE_SIZE if args.style in STYLE_KEYS else PORTRAIT_SIZE
    settings = {"base": d.base_model_id, "revision": REVISION, **source, "style": args.style,
                "size": list(size), "rank": d.lora_rank, "alpha": d.lora_alpha, "prompt": prompt}
    torch.manual_seed(cfg.train.seed)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    pipe = load_pipeline(d)
    # 使用底座的 beta 序列和训练时间步；不把推理步数当作前向扩散步数。
    scheduler = pipe.scheduler
    if scheduler.config.get("prediction_type", "epsilon") != "epsilon":
        raise ValueError("本训练入口只支持噪声预测底座")
    with torch.no_grad():
        pipe.text_encoder.eval().requires_grad_(False).to("cuda")
        emb, _ = pipe.encode_prompt(prompt, "cuda", 1, False)
        emb = emb.bfloat16()
        pipe.text_encoder.cpu()
        # 缓存 VAE 后验参数，每步仍重新采样 z、时间步和噪声。
        pipe.vae.eval().requires_grad_(False).to(device="cuda", dtype=torch.float32)
        cache = []
        keys = []
        for key, image in sketches:
            keys.append(key)
            tensor = to_tensor(image).unsqueeze(0).cuda() * 2 - 1
            posterior = pipe.vae.encode(tensor).latent_dist
            cache.append(torch.stack([posterior.mean, posterior.std], dim=1))
        if not cache:
            raise ValueError(f"未找到 {args.style} 训练稿")
        moments = torch.cat(cache)
        factor = pipe.vae.config.scaling_factor
        pipe.vae.cpu()
    unet = pipe.unet.requires_grad_(False).to(device="cuda", dtype=torch.bfloat16)
    unet.add_adapter(LoraConfig(
        r=d.lora_rank, lora_alpha=int(d.lora_alpha), init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    ))
    unet.enable_gradient_checkpointing()
    unet.train()
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    parent = warm_start(unet, args.init, settings, keys) if args.init else None
    prior_steps = parent["total_steps"] if parent else 0
    seed = cfg.train.seed
    if parent:
        # 避免重放上一段相同的抽样索引、时间步和噪声。
        seed = parent["seed"] + 1
        torch.manual_seed(seed)
    optim = torch.optim.AdamW(params, lr=lr)
    n_params = sum(p.numel() for p in params)
    print("Cached", len(moments), "sketches, trainable parameters:", n_params, flush=True)

    def save(folder: Path, completed: int) -> None:
        weights = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
        pipe.save_lora_weights(str(folder), unet_lora_layers=weights, safe_serialization=True)
        (folder / "train_keys.txt").write_text("\n".join(keys) + "\n", encoding="utf-8")
        run = {
            **settings, "n_train": len(keys), "learning_rate": lr, "seed": seed, "batch_size": args.batch_size,
            "steps": completed, "total_steps": prior_steps + completed, "init": parent, "parameters": n_params,
            "seconds": time.perf_counter() - start, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        }
        (folder / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")

    with (out / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "noise_mse", "grad_norm", "seconds"])
        for step in range(1, steps + 1):
            idx = torch.randint(len(moments), (args.batch_size,), device="cuda")
            mu, std = moments[idx].unbind(dim=1)
            z = (mu + torch.randn_like(mu) * std) * factor
            noise = torch.randn_like(z)
            t = torch.randint(scheduler.config.num_train_timesteps, (len(z),), device="cuda")
            noisy = scheduler.add_noise(z, noise, t)
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = unet(noisy.bfloat16(), t, emb.expand(len(z), -1, -1)).sample
                loss = F.mse_loss(pred.float(), noise)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optim.step()
            writer.writerow([step, loss.item(), norm.item(), time.perf_counter() - start])
            if step == 1 or step % 100 == 0 or step == steps:
                print(step, "noise MSE", round(loss.item(), 5), "seconds", round(time.perf_counter() - start, 1), flush=True)
                stream.flush()
            if args.save_every and step % args.save_every == 0 and step < steps:
                stream.flush()
                save(out / f"step-{prior_steps + step}", step)
    save(out, steps)


if __name__ == "__main__":
    main()
