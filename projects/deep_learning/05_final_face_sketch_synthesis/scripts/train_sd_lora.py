"""只用训练集画师素描拟合 SD 1.5 风格 LoRA；照片不作为微调条件。"""

import argparse
import csv
import json
from pathlib import Path
import time

from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, get_peft_model_state_dict
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import to_tensor

from face_sketch.config import load_experiment_config
from face_sketch.data.cuhk import processed
from face_sketch.diffusion import PORTRAIT_SIZE, REVISION, load_pipeline, portrait
from face_sketch.experiment import load_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    cfg = load_experiment_config(Path("configs/default.toml"))
    d = cfg.diffusion
    steps = d.train_steps if args.steps is None else args.steps
    if steps < 1 or args.batch_size < 1:
        parser.error("steps 和 batch-size 必须为正")
    if d.lora_alpha != d.lora_rank:
        parser.error("本实验导出 Diffusers 默认缩放的适配器，要求 alpha=rank")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("微调需要支持 BF16 的 CUDA 显卡")
    split, sha = load_split(cfg)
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
        emb, _ = pipe.encode_prompt(d.prompt_template, "cuda", 1, False)
        emb = emb.bfloat16()
        pipe.text_encoder.cpu()
        # 缓存 VAE 后验参数，每步仍重新采样 z、时间步和噪声。
        pipe.vae.eval().requires_grad_(False).to(device="cuda", dtype=torch.float32)
        cache = []
        for pair in split.train:
            with Image.open(processed(cfg.paths.processed_data_dir, pair.sketch_relpath)) as image:
                tensor = to_tensor(portrait(image)).unsqueeze(0).cuda() * 2 - 1
            posterior = pipe.vae.encode(tensor).latent_dist
            cache.append(torch.stack([posterior.mean, posterior.std], dim=1))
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
    optim = torch.optim.AdamW(params, lr=d.learning_rate)
    print("Cached", len(moments), "sketches, trainable parameters:", sum(p.numel() for p in params), flush=True)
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
    weights = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    pipe.save_lora_weights(str(out), unet_lora_layers=weights, safe_serialization=True)
    run = {
        "base": d.base_model_id, "revision": REVISION, "split_sha256": sha, "n_train": len(split.train),
        "size": PORTRAIT_SIZE, "rank": d.lora_rank, "alpha": d.lora_alpha, "learning_rate": d.learning_rate,
        "prompt": d.prompt_template, "seed": cfg.train.seed, "batch_size": args.batch_size,
        "steps": steps, "parameters": sum(p.numel() for p in params),
        "seconds": time.perf_counter() - start, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
    }
    (out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
