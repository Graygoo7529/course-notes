"""正向落笔小试：给结构场而非成图，预测有编号的短笔。只在训练时判别原宽渲染。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from portrait_studio.stroke_data import SIDE, UNSEEN_EDITS, errors, images
from portrait_studio.stroke_io import board
from portrait_studio.strokenet import raster
from portrait_studio.structure import PatchCritic, adversarial
if __package__:
    from .train_structure import SEEN, load_maps
else:
    from train_structure import SEEN, load_maps


FACTORS = (1.0, 0.65, *UNSEEN_EDITS)


def crops(targets: Tensor) -> Tensor:
    """以相同窗口截取所有人物与方案。只看左右发束，不输入画师素描像素。"""
    return torch.cat([targets[:, :, :, 40:40+SIDE, left:left+SIDE].flatten(0, 1)
                      for left in (0, targets.shape[-1]-SIDE)])


def centers(like: Tensor) -> Tensor:
    height, width = like.shape[-2:]
    if height % 8 or width % 4:
        raise ValueError("画布需对齐 8×4 笔画网格")
    y, x = torch.meshgrid(torch.arange(4, height, 8, device=like.device),
                          torch.arange(2, width, 4, device=like.device), indexing="ij")
    return torch.stack([x, y], -1).to(like).expand(len(like), -1, -1, -1)


def teacher(field: Tensor) -> Tensor:
    """合成笔谱：每格中心采样，沿双角切向落笔，边缘更细、更短。"""
    local = F.avg_pool2d(field, (8, 4)).permute(0, 2, 3, 1)
    mass = local[..., :1]
    direction = F.normalize(local[..., 1:], dim=-1)
    return torch.cat([centers(field), direction, 6+5*mass, 1.2+1.5*mass, (mass >= 0.45).to(field)], -1)


class Brush(nn.Module):
    """网格位置固定；网络决定是否落笔、切向、长度与宽度。"""
    def __init__(self):
        super().__init__()
        self.paint = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.SiLU(),
            nn.Conv2d(16, 32, (8, 4), (8, 4)), nn.SiLU(),
            nn.Conv2d(32, 32, 1), nn.SiLU(), nn.Conv2d(32, 5, 1),
        )

    def forward(self, field: Tensor) -> Tensor:
        raw = self.paint(field).permute(0, 2, 3, 1)
        length, width, p = raw[..., 2:].sigmoid().split(1, dim=-1)
        return torch.cat([centers(field), F.normalize(raw[..., :2], dim=-1),
                          5+11*length, 1+4*width, p], -1)


def fit(name: str, seed: int, steps: int, data: Tensor, labels: Tensor, frames: Tensor,
        val: Tensor, truth: np.ndarray, out: Path) -> dict:
    device = data.device
    torch.manual_seed(seed)
    model = Brush().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    judge = PatchCritic(4).to(device)
    d_opt = torch.optim.Adam(judge.parameters(), lr=0.0005, betas=(0.5, 0.99))
    order = np.random.default_rng(seed).integers(len(data), size=(steps, 8))
    curve = []
    for step, ids in enumerate(torch.as_tensor(order, device=device), 1):
        if step == steps*3//4:
            opt.param_groups[0]["lr"] *= 0.25
        source, slots, goal = data[ids], labels[ids], frames[ids]
        pred = model(source)
        original = raster(pred)
        edited = raster(pred, FACTORS[1])
        mask = slots[..., 6]
        geom = ((pred[..., 2:4]-slots[..., 2:4]).square().sum(-1)*mask).sum()/mask.sum().clamp_min(1)
        loss = F.binary_cross_entropy(pred[..., 6], mask) + geom
        loss = loss + 5*((original-goal[:, 0]).abs().mean()+(edited-goal[:, 1]).abs().mean())
        adv = disc = loss.new_zeros(())
        if name == "gan":
            adv, disc = adversarial(judge, d_opt, source, goal[:, :1], original[:, None])
        opt.zero_grad(set_to_none=True)
        (loss+0.05*adv).backward()
        opt.step()
        if step % 200 == 0 or step == steps:
            curve.append([step, loss.item(), adv.item(), disc.item()])
    path = out/f"{name}-{seed}.pt"
    torch.save(model.state_dict(), path)
    restored = Brush().to(device)
    restored.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    with torch.no_grad():
        pred = restored(val)
        torch.testing.assert_close(pred, model(val), rtol=0, atol=0)
    # 按一次存在概率硬选择，用 CPU 画笔从白纸反复重画，不用训练光栅器评价。
    selected = pred.cpu().numpy()
    result = images(selected, FACTORS)
    mae, response = errors(result, truth)
    np.savez_compressed(out/f"{name}-{seed}.npz", slots=selected, mae=mae, response=response)
    ii = [0, 2, 3, 5]
    board(out/f"{name}-{seed}.png", np.concatenate([truth[ii, :2], result[ii, :2]], axis=1))
    return dict(name=name, seed=seed, batch_sha256=sha256(order.tobytes()).hexdigest(),
                sha256=sha256(path.read_bytes()).hexdigest(), curve=curve, reconstruction=float(mae[:, 0].mean()),
                unseen_mae=float(mae[:, 2:].mean()), response=float(response[:, 1:].mean()),
                active=float((selected[..., 6] >= 0.5).sum((1, 2)).mean()))


def run(data: Path, out: Path, steps: int, seeds: list[int], device: str) -> None:
    if steps < 1 or len(set(seeds)) != len(seeds):
        raise ValueError("训练步数或种子无效")
    _, maps, _, targets = load_maps(data, device)
    out.mkdir(parents=True, exist_ok=False)
    torch.backends.cudnn.deterministic = True
    train, val = crops(maps[:, SEEN]), crops(targets)
    labels = teacher(train)
    frames = torch.tensor(images(labels.cpu().numpy(), FACTORS[:2]), device=device)/255
    truth = images(teacher(val).cpu().numpy(), FACTORS)
    runs = []
    report = dict(steps=steps, train=len(train), val=len(val), parameters=sum(p.numel() for p in Brush().parameters()),
                  data_sha256=sha256((data/"data.json").read_bytes()).hexdigest(), factors=FACTORS, runs=runs)
    for seed in seeds:
        for name in ("supervised", "gan"):
            record = fit(name, seed, steps, train, labels, frames, val, truth, out)
            print(name, seed, record["reconstruction"], record["response"], flush=True)
            runs.append(record)
            (out/"run.json").write_text(json.dumps(report, indent=2, allow_nan=False), "utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "out"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--steps", type=int, default=1000)
    cli.add_argument("--seeds", nargs="+", type=int, default=[42, 1024, 2026])
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    run(**vars(cli.parse_args()))
