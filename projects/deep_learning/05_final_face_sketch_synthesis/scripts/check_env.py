"""本机环境、CUDA 张量前向反向梯度、四算子契约与 SVG 矢量化闭环探针。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch
import torch.nn as nn

from face_sketch.config import load_experiment_config
from face_sketch.evaluation import compute_psnr, compute_ssim, denormalize_to_unit
from face_sketch.losses import AdversarialLoss, GradientStructureLoss, discriminator_feature_matching_loss
from face_sketch.models import (
    ConditionalPatchGAN,
    GatedUNetGenerator,
    LatentFusionSchedule,
    ResFCNGenerator,
    inject_lora_into_linear_layers,
)
from face_sketch.postprocess import sketch_to_svg


def run_probe(require_cuda: bool) -> dict[str, object]:
    root = Path(__file__).resolve().parents[1]
    cfg = load_experiment_config(root / "configs" / "default.toml")

    cuda_ok = bool(torch.cuda.is_available())
    if require_cuda and not cuda_ok:
        raise RuntimeError("要求启用 CUDA，但当前 PyTorch 环境未检测到可用 GPU")

    device = torch.device("cuda" if cuda_ok else "cpu")
    torch.manual_seed(cfg.train.seed)

    # 1. 小尺寸 FP32 冒烟测试；实际 BF16 训练在 train.py 中执行。
    probe_size = 128
    photo = torch.randn(2, cfg.data.in_channels, probe_size, probe_size, device=device)
    target = torch.randn(2, cfg.data.sketch_channels, probe_size, probe_size, device=device).clamp(-1.0, 1.0)

    op1_fcn = ResFCNGenerator(
        in_channels=cfg.data.in_channels,
        out_channels=cfg.data.sketch_channels,
        base_channels=32,
        num_downs=2,
        num_blocks=3,
    ).to(device)
    op2_unet = GatedUNetGenerator(
        in_channels=cfg.data.in_channels,
        out_channels=cfg.data.sketch_channels,
        base_channels=32,
        num_downs=3,
        use_attention_gate=True,
        norm_type=cfg.model.norm_type,
    ).to(device)
    op3_disc = ConditionalPatchGAN(
        photo_channels=cfg.data.in_channels,
        sketch_channels=cfg.data.sketch_channels,
        ndf=32,
        n_layers=3,
        use_spectral_norm=True,
    ).to(device)

    out_fcn = op1_fcn(photo)
    out_unet, unet_feats, gate_maps = op2_unet.forward_with_intermediates(photo)
    disc_real = op3_disc(photo, target)
    disc_fake = op3_disc(photo, out_unet)

    adv_fn = AdversarialLoss(cfg.gan.adv_mode)
    grad_fn = GradientStructureLoss().to(device)
    total_g_loss = (
        adv_fn.generator_loss(disc_fake.logits)
        + discriminator_feature_matching_loss(disc_real.features, disc_fake.features)
        + grad_fn(out_unet, target)
    )
    total_g_loss.backward()

    # 2. 验证 LoRA 注入与方向 B 潜空间融合加噪调度
    toy_attn = nn.ModuleDict({"to_q": nn.Linear(64, 64), "to_v": nn.Linear(64, 64)}).to(device)
    injected = inject_lora_into_linear_layers(toy_attn, target_suffixes=("to_q", "to_v"), rank=8, alpha=8.0)
    schedule = LatentFusionSchedule()
    z_gan = torch.randn(1, 4, 32, 32, device=device)
    zt, _, t0 = schedule.perturb_gan_latent(z_gan, strength=cfg.diffusion.fusion_strength)

    # 3. 验证评测与 SVG 矢量化导出
    pred_u = denormalize_to_unit(out_unet.detach())
    targ_u = denormalize_to_unit(target)
    psnr_val = compute_psnr(pred_u, targ_u)
    ssim_val = compute_ssim(pred_u, targ_u)

    canvas = np.full((128, 128), 250, dtype=np.uint8)
    y_grid, x_grid = np.ogrid[:128, :128]
    ring = np.abs(np.hypot(x_grid - 64.0, y_grid - 64.0) - 36.0) <= 2.2
    canvas[ring] = 25
    vec_res = sketch_to_svg(canvas, cfg.vectorize)

    if device.type == "cuda":
        torch.cuda.synchronize()

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if cuda_ok else None,
        "cuhk_archive_exists": (cfg.paths.shared_datasets_root / "cuhk-kaggle-v1.zip").is_file(),
        "split_manifest_exists": cfg.paths.splits_manifest.is_file(),
        "sd_model_index_exists": (cfg.diffusion.local_model_dir / "model_index.json").is_file(),
        "shapes": {
            "op1_res_fcn": list(out_fcn.shape),
            "op2_gated_unet": list(out_unet.shape),
            "unet_gate_maps": len(gate_maps),
            "unet_multiscale_feats": len(unet_feats),
            "op3_patchgan_logits": list(disc_fake.logits.shape),
            "patchgan_receptive_field": ConditionalPatchGAN.compute_receptive_field(3),
            "op4_lora_injected_layers": injected,
            "fusion_latent_zt": list(zt.shape),
            "fusion_t0": t0,
            "fusion_snr_t0": round(schedule.snr(t0), 4),
        },
        "metrics_probe": {"psnr_db": round(psnr_val, 3), "ssim": round(ssim_val, 4)},
        "svg_probe": {"subpaths": vec_res.num_subpaths, "anchors": vec_res.num_anchors},
        "status": "ok",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true", help="若无可用 CUDA GPU 则返回非零退出码")
    parser.add_argument("--output", type=Path, help="可选的 JSON 报告输出路径")
    args = parser.parse_args()

    report = run_probe(require_cuda=args.require_cuda)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
