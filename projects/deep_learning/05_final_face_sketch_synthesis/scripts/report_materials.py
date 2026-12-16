"""从首轮验证输出、训练日志和 GAN 权重重建报告插图与数值，不执行优化器更新。"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from face_sketch.config import ExperimentConfig, load_experiment_config
from face_sketch.data.cuhk import CuhkPairs
from face_sketch.experiment import load_generator, load_split
from face_sketch.losses import AdversarialLoss, GradientStructureLoss, discriminator_feature_matching_loss
from face_sketch.models import ConditionalPatchGAN


REGIONS = {
    "center": (12, 16, 192, 240),
    "hair": (50, 36, 154, 92),
    "eyes": (50, 101, 154, 157),
}


def local_detail(pilot: Path, ids: list[str], out: Path) -> None:
    # 只用相同分辨率、完整生成的 0.60 组。窗口按左、上、右、下，右下端不含。
    root = pilot / "equal-strength"
    labels = {"photo": "Photo", "artist": "Artist", "cnn": "CNN", "unet": "U-Net", "gan": "cGAN",
              "fusion": "Fusion 0.60"}
    examples = ["f1-014-01", "m-061-01"]
    board = Image.new("RGB", (216 * len(labels), 516), "white")
    draw = ImageDraw.Draw(board)
    values = {}
    for col, (key, label) in enumerate(labels.items()):
        draw.text((216 * col + 12, 5), label, fill="#203852", font_size=19)
        samples = []
        for person in ids:
            with Image.open(root / person / f"{key}.png") as im:
                if im.size != (204, 256):
                    raise ValueError("报告窗口仅适用于首轮 204×256 图像")
                samples.append(np.asarray(im.convert("L"), dtype=np.float32))
                if person in examples:
                    top = 36 + 238 * examples.index(person)
                    for j, region in enumerate(("hair", "eyes")):
                        crop = im.crop(REGIONS[region]).resize((208, 112), Image.Resampling.BILINEAR)
                        board.paste(crop, (216 * col + 4, top + 114 * j))
        values[key] = np.stack(samples)
    board.save(out / "details.png")
    measurements = {}
    for name, stack in values.items():
        residual = np.stack([np.abs(a - cv2.GaussianBlur(a, (0, 0), 1.2)) for a in stack])
        measurements[name] = {
            roi: float(residual[:, y1:y2, x1:x2].mean()) for roi, (x1, y1, x2, y2) in REGIONS.items()
        }
    mae = {f"{a}-{b}": float(np.abs(values[a] - values[b]).mean())
           for a, b in (("cnn", "unet"), ("cnn", "gan"), ("unet", "gan"))}
    summary = {"ids": ids, "boxes": REGIONS, "sigma": 1.2, "mean_absolute_residual": measurements, "mae": mae}
    (out / "detail.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def curves(pilot: Path, out: Path) -> None:
    data = {}
    for name, directory in (("CNN", "cnn"), ("U-Net", "unet-gn"), ("cGAN", "gan-gn")):
        with (pilot / directory / "history.csv").open(encoding="utf-8") as stream:
            data[name] = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    canvas = Image.new("RGB", (1440, 420), "#f1f5fa")
    draw = ImageDraw.Draw(canvas)
    colors = ["#027874", "#6654bf", "#c35218"]
    for panel, (title, field) in enumerate((("Validation SSIM", "val_ssim"), ("Training L1", "l1"),
                                             ("cGAN losses", "adv"))):
        series = ({"D": [r["d"] for r in data["cGAN"]], "G (adv)": [r["adv"] for r in data["cGAN"]]}
                  if field == "adv" else {name: [r[field] for r in rows] for name, rows in data.items()})
        low = min(map(min, series.values()))
        high = max(map(max, series.values()))
        span = max(high - low, 0.01)
        end = max(map(len, series.values()))
        x = panel * 480 + 12
        draw.rounded_rectangle((x, 12, x + 456, 405), 12, fill="white")
        draw.text((x + 22, 28), title, fill="#1b344f", font_size=24)
        for i in range(5):
            y = 335 - 55 * i
            draw.line((x + 77, y, x + 430, y), fill="#d4dee8")
            draw.text((x + 12, y - 9), f"{low + i * span / 4:.3f}", fill="#426080", font_size=16)
        for j, (label, vals) in enumerate(series.items()):
            draw.text((x + 80 + j * 112, 71), label, fill=colors[j], font_size=18)
            points = [(x + 77 + 353 * i / (end - 1), 335 - 220 * (val - low) / span)
                      for i, val in enumerate(vals)]
            draw.line(points, fill=colors[j], width=3, joint="curve")
        for epoch in (1, end // 4, end // 2, 3 * end // 4, end):
            draw.text((x + 71 + 353 * (epoch - 1) / (end - 1), 345), str(epoch), fill="#426080", font_size=16)
        draw.text((x + 216, 375), "Epoch", fill="#426080", font_size=16)
    canvas.save(out / "curves.png")


def gradients(cfg: ExperimentConfig, pilot: Path, out: Path) -> None:
    split, sha = load_split(cfg)
    data = CuhkPairs(cfg, split.val, augment=False)
    # 复核历史实验时应使用随权重保存的配置，而不是后来调整过的损失系数。
    g = load_experiment_config(pilot / "gan-gn/config.toml").gan
    adv = AdversarialLoss(g.adv_mode)
    sobel = GradientStructureLoss()
    for name in ("best", "last"):
        path = pilot / f"gan-gn/{name}.pt"
        net = load_generator(path, cfg, sha, "gan").eval()
        state = torch.load(path, map_location="cpu", weights_only=True)
        disc = ConditionalPatchGAN(ndf=g.ndf, n_layers=g.n_layers, use_spectral_norm=g.use_spectral_norm)
        disc.load_state_dict(state["discriminator"])
        disc.eval().requires_grad_(False)
        parameters = list(net.parameters())
        rows = []
        for i, item in enumerate(split.val):
            x, y = data[i]
            pred = net(x[None])
            real, fake = disc(x[None], y[None]), disc(x[None], pred)
            terms = (
                g.lambda_l1 * F.l1_loss(pred, y[None]) + g.lambda_grad * sobel(pred, y[None]),
                adv.generator_loss(fake.logits),
                g.lambda_fm * discriminator_feature_matching_loss(real.features, fake.features),
            )
            sup, adversarial, fm = [
                torch.cat([p.flatten() for p in torch.autograd.grad(loss, parameters, retain_graph=j < 2)])
                for j, loss in enumerate(terms)
            ]
            norm = sup.norm()
            rows.append({
                "id": item.subject_id, "epoch": state["epoch"],
                "adv_over_sup": float(adversarial.norm() / norm),
                "fm_over_sup": float(fm.norm() / norm),
                "cos": float(torch.dot(sup, adversarial) / (norm * adversarial.norm())),
            })
            del sup, adversarial, fm
        with (out / f"gradients-{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(name, {k: np.median([float(row[k]) for row in rows]).item() for k in ("adv_over_sup", "fm_over_sup", "cos")},
              "negative", sum(float(row["cos"]) < 0 for row in rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("outputs/pilot"))
    parser.add_argument("--out", type=Path, default=Path("outputs/report"))
    parser.add_argument("--gradients", action="store_true", help="另在 CPU 上逐人复核梯度，约需数分钟")
    args = parser.parse_args()
    cfg = load_experiment_config(args.pilot / "gan-gn/config.toml")
    split, sha = load_split(cfg)
    run = json.loads((args.pilot / "equal-strength/summary.json").read_text(encoding="utf-8"))
    if run["split"] != "val" or run["split_sha256"] != sha or run["fusion_strength"] != 0.6:
        raise ValueError("需要相同 CUHK 划分的验证集，融合强度 0.60")
    args.out.mkdir(parents=True, exist_ok=True)
    local_detail(args.pilot, [p.subject_id for p in split.val], args.out)
    curves(args.pilot, args.out)
    if args.gradients:
        torch.set_num_threads(4)
        gradients(cfg, args.pilot, args.out)


if __name__ == "__main__":
    main()
