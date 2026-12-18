"""E3 S0/S1：在同一批次序列和初始化下比较重建、加倍重建、增加编辑监督。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from portrait_studio.stroke_data import (
    PAPER, TRAIN_EDITS, UNSEEN_EDITS, images, scenes, simple_scenes, single_errors,
)
from portrait_studio.strokenet import StrokeNet, objective, raster, training_modes
import torch
from torch import Tensor


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@torch.no_grad()
def validation(model: StrokeNet, frames: Tensor) -> tuple[Tensor, Tensor]:
    """训练曲线用整组验证块的软输出；最终另外用 NumPy 画笔评硬选择。"""
    model.eval()
    slots = model(frames[:, 0])
    recon = torch.cat([raster(batch) for batch in slots.split(8)])
    thin = torch.cat([raster(batch, TRAIN_EDITS[0]) for batch in slots.split(8)])
    model.train()
    return slots, torch.stack([(recon-frames[:, 0]).abs().mean(), (thin-frames[:, 1]).abs().mean()])*255


def fit(seed: int, mode: str, labels: Tensor, train: Tensor, val: Tensor,
        batches: np.ndarray, out: Path) -> tuple[np.ndarray, dict]:
    torch.manual_seed(seed)
    model = StrokeNet().to(train.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    order = torch.as_tensor(batches, device=train.device)
    curve = []
    start = perf_counter()
    for step, ids in enumerate(order, 1):
        frames = train[ids]
        x = frames[:, 0]
        pred = model(x)
        if mode in ("edit", "response"):
            j = (step - 1) % len(TRAIN_EDITS)
            loss = objective(pred, labels[ids], x, factor=TRAIN_EDITS[j], edited=frames[:, j+1],
                             response=mode == "response")
        else:
            loss = objective(pred, labels[ids], x, edited=x if mode == "double" else None)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 200 == 0 or step == len(batches):
            slots, errors = validation(model, val)
            if not torch.isfinite(errors).all() or not torch.isfinite(loss):
                raise FloatingPointError(f"{mode} / {seed} / {step}")
            recon, thin = errors.tolist()
            curve.append({"step": step, "batch_loss": loss.item(), "soft_mae": recon, "soft_thin_mae": thin})
            print(seed, mode, step, f"soft MAE {recon:.3f} / {thin:.3f}", flush=True)

    seconds = perf_counter() - start
    checkpoint = out / f"{mode}-{seed}.pt"
    torch.save(model.state_dict(), checkpoint)
    restored = StrokeNet()
    restored.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    again, _ = validation(restored.to(train.device), val)
    torch.testing.assert_close(again, slots, rtol=0, atol=0)
    return again.cpu().numpy(), {
        "seed": seed, "mode": mode, "seconds_with_validation": seconds, "curve": curve,
        "parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint": checkpoint.name, "sha256": digest(checkpoint), "reload_exact": True,
    }


def overfit(out: Path, device: str) -> None:
    # 用非轴对齐、非饱和的单笔检验反传；与 8 块的参数收敛分开检查。
    line = torch.tensor([[[23.3, 30.2, 0.6, 0.8, 11.3, 2.5, 0.7]]], dtype=torch.double,
                        requires_grad=True)
    torch.autograd.gradcheck(raster, (line,), fast_mode=True)
    labels = simple_scenes()
    gt = images(labels, (1.0, *TRAIN_EDITS))
    frames = torch.tensor(gt, device=device)/255
    batches = np.tile(np.arange(len(labels)), (500, 1))
    pred, stats = fit(42, "s0", torch.tensor(labels, device=device), frames, frames, batches, out)
    stats.update(single_errors(pred, labels))
    stats["gradcheck"] = True
    stats["counts"] = (pred[..., 6] >= 0.5).sum(axis=(1, 2, 3)).tolist()
    stats["hard_mae"] = float(np.abs(images(pred, (1.0,))[:, 0].astype(float)-gt[:, 0]).mean())
    write(out / "s0.json", stats)
    if (stats["counts"] != [1]*6 + [2]*2 or stats["matched"] != 6
            or stats["width_relative_median"] > 0.10 or stats["endpoint_px_mean"] > 1):
        raise RuntimeError("S0 笔数、单笔线宽或中心线未收敛，停止 S1")


def run(out: Path, device: str, seeds: list[int], steps: int, *, response: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=False)
    torch.backends.cudnn.deterministic = True
    overfit(out, device)
    if steps == 0:
        return
    config = {
        "torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__,
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "steps": steps, "batch": 8, "lr": 0.001, "seeds": seeds, "response": response,
        "splits": {"train": [3101, 2048], "val": [3102, 256], "reserved_not_used": [3103, 256]},
        "runs": [],
    }
    tensors = {}
    for split in ("train", "val"):
        labels = scenes(*config["splits"][split])
        factors = (1.0, *TRAIN_EDITS) if split == "train" else (1.0, *TRAIN_EDITS, *UNSEEN_EDITS)
        frames = images(labels, factors)
        path = out / f"{split}.npz"
        np.savez_compressed(path, labels=labels, paper=PAPER, factors=factors, frames=frames)
        config[f"{split}_sha256"] = digest(path)
        tensors[split] = torch.tensor(labels, device=device), torch.tensor(frames, device=device)/255
    labels, train = tensors["train"]
    _, val = tensors["val"]
    for seed in seeds:
        batches = np.random.default_rng(seed).integers(len(train), size=(steps, 8))
        for mode in training_modes(response):
            _, stats = fit(seed, mode, labels, train, val, batches, out)
            config["runs"].append(stats)
            write(out / "run.json", config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 1024, 2026])
    parser.add_argument("--steps", type=int, default=2000, help="0 仅执行 S0")
    parser.add_argument("--response", action="store_true", help="追加直接监督编辑前后灰度差的配对组")
    args = parser.parse_args()
    if args.steps < 0 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("步数与种子须非负，种子不得重复")
    run(args.out, args.device, args.seeds, args.steps, response=args.response)
