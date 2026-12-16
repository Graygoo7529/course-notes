"""教学实验：用可微线段拟合一块训练集画稿。只优化该图的笔画，不训练跨图网络。"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from face_sketch.config import load_experiment_config
from face_sketch.data.cuhk import processed
from face_sketch.experiment import load_split


def render(strokes: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """N×6：[x0, y0, x1, y1, 单笔半高全宽, 中心不透明度]，返回白底灰度图。"""
    x0, y0, x1, y1, thickness, alpha = strokes[:, :, None, None].unbind(dim=1)
    x = torch.arange(width, device=strokes.device) + 0.5
    y = torch.arange(height, device=strokes.device)[:, None] + 0.5
    dx, dy = x1 - x0, y1 - y0
    t = ((x - x0) * dx + (y - y0) * dy) / (dx.square() + dy.square()).clamp_min(1e-6)
    t = t.clamp(0, 1)
    distance2 = (x - x0 - t * dx).square() + (y - y0 - t * dy).square()
    coverage = torch.exp(-4 * math.log(2) * distance2 / thickness.square())
    return (1 - alpha * coverage).prod(dim=0)


def fit(target: torch.Tensor) -> list[dict]:
    height, width = target.shape
    # 用深色像素初始化中心。后续迭代的笔画编号固定，与画师下笔顺序无关。
    rng = np.random.default_rng(2026)
    prob = (0.02 + (1 - target.cpu().numpy()) ** 1.5).ravel()
    y, x = np.unravel_index(rng.choice(prob.size, 192, p=prob / prob.sum()), target.shape)
    initial = np.stack((x - 1.5, y + 0.5, x + 2.5, y + 0.5), axis=1)
    ends = torch.tensor(initial, dtype=torch.float32, device=target.device, requires_grad=True)
    brush = torch.zeros((len(x), 2), device=target.device, requires_grad=True)
    optim = torch.optim.Adam([ends, brush], lr=0.1)
    records = []
    for step in range(241):
        thickness = 0.6 + 3.0 * torch.sigmoid(brush[:, :1] - 1.5)
        alpha = 0.95 * torch.sigmoid(brush[:, 1:] - 1)
        strokes = torch.cat((ends, thickness, alpha), dim=1)
        pred = render(strokes, height, width)
        loss = (pred - target).square().mean()
        if step in (0, 20, 80, 240):
            mae = float((pred - target).detach().abs().mean()) * 255
            records.append({"step": step, "mae": mae, "strokes": strokes.detach().cpu().tolist()})
            print(f"step={step}, MAE (0–255)={mae:.3f}")
        if step == 240:
            break
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="新建的本地结果目录")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    cfg = load_experiment_config(Path("configs/default.toml"))
    split, sha = load_split(cfg)
    pair = next(p for p in split.train if p.subject_id == "m-086-01")
    box = (76, 98, 180, 146)
    with Image.open(processed(cfg.paths.processed_data_dir, pair.sketch_relpath)) as im:
        if im.size != (256, 256):
            raise ValueError("示例坐标基于 256×256 的 CUHK 处理图")
        crop = im.convert("L").crop(box)
    args.out.mkdir(parents=True, exist_ok=False)
    if args.device == "cpu":
        torch.set_num_threads(4)
    target = torch.tensor(np.array(crop), device=args.device, dtype=torch.float32) / 255
    records = fit(target)
    info = {"subject": pair.subject_id, "split_sha256": sha, "box": box, "frames": records,
            "device": args.device, "columns": ["x0", "y0", "x1", "y1", "width", "opacity"]}
    (args.out / "strokes.json").write_text(json.dumps(info), encoding="utf-8")
    crop.save(args.out / "target.png")
    panels = [("Target", crop)]
    for row in records:
        pixels = render(torch.tensor(row["strokes"]), crop.height, crop.width)
        image = Image.fromarray((pixels * 255).round().byte().numpy())
        image.save(args.out / f"step-{row['step']}.png")
        panels.append((f"Step {row['step']}   /   MAE {row['mae']:.2f}", image))
    edited = torch.tensor(records[-1]["strokes"])
    edited[:, 4] *= 0.6
    thin = render(edited, crop.height, crop.width)
    panels.append(("Step 240   /   Width x 0.60", Image.fromarray((thin * 255).round().byte().numpy())))
    board = Image.new("RGB", (3 * 428, 2 * 234), "#eef3f5")
    draw = ImageDraw.Draw(board)
    for i, (title, panel) in enumerate(panels):
        x, y = 6 + i % 3 * 428, i // 3 * 234
        draw.text((x + 5, y + 7), title, fill="#213947", font_size=18)
        board.paste(panel.resize((416, 192), Image.Resampling.BILINEAR), (x, y + 34))
    board.save(args.out / "comparison.png")


if __name__ == "__main__":
    main()
