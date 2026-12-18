"""只读 S1 验证集与权重，按同一硬选择重绘全部倍率；另作噪声和可选的旧生成稿诊断。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from portrait_studio.stroke_data import (
    CELL, GRID, TRAIN_EDITS, UNSEEN_EDITS, crossing_gaps, errors, images, single_errors,
)
from portrait_studio.stroke_io import board, probes, verify
from portrait_studio.strokenet import StrokeNet, raster, refine, training_modes
import torch


FACTORS = (1.0, *TRAIN_EDITS, *UNSEEN_EDITS)


def metrics(output: np.ndarray, target: np.ndarray) -> dict:
    mae, response = errors(output, target)
    return {"mae": mae.mean(0).tolist(), "response": response.mean(0).tolist(),
            "unseen_mae": float(mae[:, -2:].mean()), "unseen_response": float(response[:, -2:].mean())}


def random_geometry(slots: np.ndarray, seed: int) -> np.ndarray:
    """只随机化格内几何，沿用网络选出的槽，不是独立检测器。"""
    # 每个槽连续抽五个数。末尾追加旧稿诊断，不能改变前面合成场景的随机初值。
    draws = np.random.default_rng(seed).random((*slots.shape[:-1], 5))
    random = slots.copy()
    y, x = np.indices((GRID, GRID))
    random[..., :2] = CELL*(np.stack((x, y), -1)[:, :, None] + draws[..., :2])
    angle = draws[..., 2]*2*np.pi
    random[..., 2], random[..., 3] = np.cos(angle), np.sin(angle)
    random[..., 4:6] = [5, 1] + draws[..., 3:]*[11, 4]
    return random


def fit_diagnostic(out: Path, run: dict, slots: np.ndarray, target: np.ndarray,
                   patches: np.ndarray | None, device: str) -> dict:
    """每块独立优化。所有输入只用原宽拟合，结束后再看编辑目标。"""
    name = f"{run['mode']}-{run['seed']}"
    n = len(target)
    gray = target[:, 0] if patches is None else np.concatenate([target[:, 0], patches])
    frames = torch.tensor(gray, device=device)/255
    results = {}
    show = [0, 1, 2, 3, *range(n, len(gray))]
    panels = [gray[show, None], images(slots[show], (1.0, TRAIN_EDITS[0]))]
    starts = {"fit": slots}
    if run["mode"] == "edit":
        starts["random_fit"] = random_geometry(slots, run["seed"])
    for label, start in starts.items():
        init = torch.tensor(start, device=device)
        if device == "cuda":
            torch.cuda.synchronize()
        t = perf_counter()
        pred = torch.cat([refine(a, b) for a, b in zip(init.split(8), frames.split(8), strict=True)]).cpu().numpy()
        seconds = perf_counter()-t
        np.testing.assert_array_equal(pred[..., 6], slots[..., 6] >= 0.5)
        if not np.isfinite(pred).all():
            raise FloatingPointError(f"{name} / {label}")
        np.save(out / f"{name}-{label}.npy", pred)
        output = images(pred, FACTORS)
        panels.append(output[show, :2])
        results[label] = metrics(output[:n], target)
        results[label]["seconds_with_readback"] = seconds
        if patches is not None:
            results[label]["probe_mae"] = np.abs(output[n:, 0].astype(float)-patches).mean((1, 2)).tolist()
            results[label]["probe_width_at_limit"] = [
                int(((s[..., 5] >= 4.999) & (s[..., 6] == 1)).sum()) for s in pred[n:]
            ]
    board(out / f"fit-{name}.png", np.concatenate(panels, axis=1))
    return results


@torch.no_grad()
def evaluate(root: Path, out: Path, device: str, probe: Path | None, fit: bool) -> None:
    config = json.loads((root / "run.json").read_text(encoding="utf-8"))
    modes = training_modes(config.get("response", False))
    expected = [(s, m) for s in config["seeds"] for m in modes]
    if [(r["seed"], r["mode"]) for r in config["runs"]] != expected:
        raise ValueError("配对训练尚未完成")
    verify(root / "val.npz", config["val_sha256"])
    with np.load(root / "val.npz") as data:
        np.testing.assert_array_equal(data["factors"], FACTORS)
        truth, target = data["labels"], data["frames"]
    original = target[:, 0]
    noise = np.random.default_rng(3104).normal(0, 8, original.shape)
    noisy = np.clip(np.rint(original + noise), 0, 255).astype(np.uint8)
    patches = probes(probe) if probe is not None else None
    out.mkdir(parents=True, exist_ok=False)
    results = []
    examples = {}
    paired: dict[str, list[np.ndarray]] = {m: [] for m in modes}
    for run in config["runs"]:
        mode, seed = run["mode"], run["seed"]
        name = f"{mode}-{seed}"
        path = root / run["checkpoint"]
        verify(path, run["sha256"])
        model = StrokeNet()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model.to(device).eval()
        slots = model(torch.tensor(original, device=device)/255)
        pred = slots.cpu().numpy()
        hard = images(pred, FACTORS)
        soft = torch.cat([torch.stack([raster(b, k) for k in FACTORS], 1) for b in slots.split(8)])
        soft_u8 = (soft*255).round().byte().cpu().numpy()
        noisy_slots = model(torch.tensor(noisy, device=device)/255).cpu().numpy()
        selected = pred[..., 6] >= 0.5
        row = {
            "seed": seed, "mode": mode, "sha256": run["sha256"],
            "hard": metrics(hard, target), "soft": metrics(soft_u8, target),
            "noisy_hard": metrics(images(noisy_slots, FACTORS), target),
            "active": float(selected.sum()/len(pred)),
            "total_length_px_mean": float(pred[..., 4][selected].sum()/len(pred)),
            "saturated": int(selected.all(axis=(1, 2, 3)).sum()),
            **single_errors(pred, truth), **crossing_gaps(truth, target[:, -2], hard[:, -2]),
        }
        mae, response = errors(hard, target)
        np.savez_compressed(out / f"{name}.npz", slots=pred, mae=mae, response=response)
        paired[mode].append(response[:, -2:].mean(1))
        if seed == config["seeds"][0]:
            examples[mode] = hard
        sample = pred
        if patches is not None:
            guess = model(torch.tensor(patches, device=device)/255).cpu().numpy()
            sample = np.concatenate([sample, guess])
            rendered = images(guess, (1.0, 0.65))
            row["probe"] = {
                "active": (guess[..., 6] >= 0.5).sum((1, 2, 3)).tolist(),
                "mae": np.abs(rendered[:, 0].astype(float)-patches).mean((1, 2)).tolist(),
            }
            board(out / f"probe-{name}.png", np.concatenate((patches[:, None], rendered), 1))
        if fit:
            row["refinement"] = fit_diagnostic(out, run, sample, target, patches, device)
        results.append(row)
        print(name, "unseen MAE / response", row["hard"]["unseen_mae"], row["hard"]["unseen_response"], flush=True)

    # 先对同一场景的种子取平均，不能把 3 次初始化当作 3 个独立场景。
    avg = {m: np.mean(values, axis=0) for m, values in paired.items()}
    wins = {m: int((avg["edit"] < avg[m]).sum()) for m in ("base", "double")}
    worst = int(np.argmax(paired["edit"][0]))
    ids = [0, 1, 2, 3, worst]
    board(out / "comparison.png", np.stack([original[ids], target[ids, -2],
          *(examples[m][ids, -2] for m in modes)], 1))
    report = {
        "factors": FACTORS, "val_sha256": config["val_sha256"], "examples": ids,
        "target_active": float(truth[..., 6].sum()/len(truth)),
        "unchanged": metrics(np.broadcast_to(original[:, None], target.shape), target),
        "edit_response_wins": wins, "scenes": len(target), "runs": results,
    }
    if "response" in modes:
        report["direct_response_wins"] = {m: int((avg["response"] < avg[m]).sum()) for m in modes[:-1]}
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--probe", type=Path, help="可选：05 的 outputs/report/region-probe 目录")
    parser.add_argument("--fit", action="store_true", help="追加固定选笔的逐图拟合诊断")
    args = parser.parse_args()
    evaluate(args.run, args.out, args.device, args.probe, args.fit)
