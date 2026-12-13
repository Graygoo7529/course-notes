"""训练 Res-FCN、门控 U-Net 或条件 GAN；只按验证集 SSIM 选权重。"""

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from face_sketch.config import ExperimentConfig, load_experiment_config
from face_sketch.data.cuhk import CuhkPairs
from face_sketch.experiment import generator, load_generator, load_split, validate
from face_sketch.losses import AdversarialLoss, GradientStructureLoss, ImageReplayBuffer, discriminator_feature_matching_loss
from face_sketch.models import ConditionalPatchGAN


class Trainer:
    def __init__(self, cfg: ExperimentConfig, route: str, device: torch.device):
        self.device = device
        self.cfg = cfg
        self.net = generator(cfg, route).to(device)
        t, g = cfg.train, cfg.gan
        self.optim = torch.optim.Adam(self.net.parameters(), lr=t.lr_g, betas=(t.beta1, t.beta2))
        self.amp = device.type == "cuda" and t.amp_dtype == "bfloat16" and torch.cuda.is_bf16_supported()
        self.sobel = GradientStructureLoss().to(device)
        self.route = route
        self.disc = None
        if route == "gan":
            self.disc = ConditionalPatchGAN(ndf=g.ndf, n_layers=g.n_layers, use_spectral_norm=g.use_spectral_norm).to(device)
            self.optim_d = torch.optim.Adam(self.disc.parameters(), lr=t.lr_d, betas=(t.beta1, t.beta2))
            self.adv = AdversarialLoss(g.adv_mode)
            self.replay = ImageReplayBuffer(g.replay_buffer_size, seed=t.seed)

    def step(self, x: torch.Tensor, y: torch.Tensor) -> dict[str, float]:
        x, y = x.to(self.device), y.to(self.device)
        self.optim.zero_grad(set_to_none=True)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            pred = self.net(x)
        losses = {"l1": F.l1_loss(pred.float(), y)}
        g = self.cfg.gan
        loss = losses["l1"]
        if self.route != "cnn":
            losses["grad"] = self.sobel(pred.float(), y)
            loss = g.lambda_l1 * loss + g.lambda_grad * losses["grad"]

        if self.disc is not None:
            # D 步只接收分离计算图的条件对；G 步必须使用当前 batch，不能用重放池。
            self.disc.train().requires_grad_(True)
            self.optim_d.zero_grad(set_to_none=True)
            old_x, old_pred = self.replay.query(x, pred)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                real = self.disc(x, y).logits
                fake = self.disc(old_x, old_pred).logits
                losses["d"] = self.adv.discriminator_loss(real, fake)
            losses["d"].backward()
            self.optim_d.step()
            # 同一份更新后的判别器提取真实/生成特征，冻结参数和谱归一化状态。
            self.disc.eval().requires_grad_(False)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                target = self.disc(x, y)
                current = self.disc(x, pred)
                losses["adv"] = self.adv.generator_loss(current.logits)
                losses["fm"] = discriminator_feature_matching_loss(target.features, current.features)
            loss = loss + losses["adv"] + g.lambda_fm * losses["fm"]
        losses["g"] = loss
        loss.backward()
        values = {k: v.detach().item() for k, v in losses.items()}
        if not all(map(math.isfinite, values.values())):
            raise FloatingPointError(values)
        self.optim.step()
        return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=["cnn", "unet", "gan"])
    parser.add_argument("--out", required=True, type=Path, help="新的实验目录，避免覆盖已有权重")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--init", type=Path, help="可选：用监督 U-Net 生成器初始化 GAN")
    parser.add_argument("--overfit", type=int, help="仅用训练集前 N 对且关闭增强，供排错")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    source = Path("configs/default.toml")
    cfg = load_experiment_config(source)
    t = cfg.train
    epochs = t.epochs if args.epochs is None else args.epochs
    decay = t.decay_start_epoch if args.epochs is None else epochs // 2
    device = torch.device(args.device)
    torch.manual_seed(t.seed)
    split, sha = load_split(cfg)
    if epochs < 1 or (args.overfit is not None and not 1 <= args.overfit <= len(split.train)):
        parser.error("检查训练轮数或 overfit 样本数")
    if args.init and args.route != "gan":
        parser.error("--init 仅用于 GAN")
    train = CuhkPairs(cfg, split.train[:args.overfit], augment=args.overfit is None)
    batches = DataLoader(train, batch_size=t.batch_size, shuffle=True,
                         generator=torch.Generator().manual_seed(t.seed))
    val = DataLoader(CuhkPairs(cfg, split.val, augment=False), batch_size=t.batch_size)
    trainer = Trainer(cfg, args.route, device)
    if args.init:
        trainer.net.load_state_dict(load_generator(args.init, cfg, sha, "unet").state_dict())
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source, out / "config.toml")
    run = {**vars(args), "epochs": epochs, "batch_size": t.batch_size, "bf16": trainer.amp,
           "norm_type": cfg.model.norm_type if args.route != "cnn" else "instance",
           "split_sha256": sha, "n_train": len(train), "n_val": len(split.val),
           "size": cfg.data.image_size, "torch": str(torch.__version__),
           "hardware": torch.cuda.get_device_name() if device.type == "cuda" else "cpu"}
    best = -math.inf
    start = time.perf_counter()
    with (out / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        for epoch in range(1, epochs + 1):
            scale = min(1.0, (epochs + 1 - epoch) / (epochs + 1 - decay))
            trainer.optim.param_groups[0]["lr"] = t.lr_g * scale
            if trainer.disc is not None:
                trainer.optim_d.param_groups[0]["lr"] = t.lr_d * scale
            trainer.net.train()
            totals: dict[str, float] = {}
            for x, y in batches:
                for key, value in trainer.step(x, y).items():
                    totals[key] = totals.get(key, 0.0) + value * len(x)
            metrics = validate(trainer.net, val, device)
            row = {"epoch": epoch, "lr": t.lr_g * scale, **{k: v / len(train) for k, v in totals.items()},
                   **{f"val_{k}": v for k, v in metrics.items()}, "seconds": time.perf_counter() - start}
            if epoch == 1:
                writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                print(args.route, {k: round(v, 5) for k, v in row.items()}, flush=True)
            if metrics["ssim"] > best or epoch == epochs:
                checkpoint = {"epoch": epoch, "route": args.route, "size": cfg.data.image_size,
                              "norm_type": run["norm_type"],
                              "split_sha256": sha, "generator": trainer.net.state_dict()}
                if trainer.disc is not None:
                    checkpoint["discriminator"] = trainer.disc.state_dict()
                if metrics["ssim"] > best:
                    best = metrics["ssim"]
                    torch.save(checkpoint, out / "best.pt")
                    run.update(best_epoch=epoch, best_val=metrics)
                if epoch == epochs:
                    torch.save(checkpoint, out / "last.pt")
            run["seconds"] = time.perf_counter() - start
            (out / "run.json").write_text(json.dumps(run, default=str, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
