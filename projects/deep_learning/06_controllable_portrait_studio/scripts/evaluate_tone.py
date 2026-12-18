"""E3.2：冻结 S1 网络，分离底色、墨量与选笔时机。默认不读取人像。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from portrait_studio.stroke_io import board, probes, verify
from portrait_studio.strokenet import StrokeNet
from portrait_studio.tone_data import FACTORS, FAMILIES, measurements, repaint, samples
from portrait_studio.tone_fit import METHODS, fit_batches, prepare_inputs
import torch


@torch.no_grad()
def compare(model: StrokeNet, original: np.ndarray, folder: Path, device: str, steps: int,
            *, synthetic: tuple[np.ndarray, np.ndarray] | None = None) -> dict:
    """单独调用两次，旧稿不能改变合成批次大小、网络初值或评测分母。"""
    folder.mkdir()
    gray = torch.tensor(original, device=device)/255
    initial, bases = prepare_inputs(model, gray)
    if synthetic is not None:
        paper, target = synthetic
        bases["true"] = torch.tensor(paper, device=device)/255
    report = {}
    for name, (base, ink, norm) in METHODS.items():
        if base not in bases:
            continue
        if gray.is_cuda:
            torch.cuda.synchronize()
        before = perf_counter()
        slots, tone, alpha = fit_batches(initial[norm], gray, bases[base], learn_base=base == "joint",
                                        ink=ink, steps=steps)
        seconds = perf_counter() - before
        out = repaint(slots, tone, alpha)
        for i, k in enumerate(FACTORS[1:], 1):
            if (k < 1 and np.any(out[:, i] < out[:, 0])) or (k > 1 and np.any(out[:, i] > out[:, 0])):
                raise AssertionError("改宽时亮度变化方向错误")
        active = slots[..., 6] == 1
        delta = out[:, 1].astype(float) - out[:, 0]
        scores = {
            "active": active.sum((1, 2, 3)),
            "at_limit": (active & (slots[..., 5] >= 4.999)).sum((1, 2, 3)),
            "lightening65": delta.mean((1, 2)),
            "unchanged65": (delta == 0).all((1, 2)),
            "recon": np.abs(out[:, 0].astype(float)-original).mean((1, 2)),
        }
        rows = [original, tone, out[:, 0], out[:, 1]]
        if synthetic is not None:
            scores.update(measurements(out, target, tone, paper))
            rows.extend([paper, target[:, 1]])
        np.savez_compressed(folder / f"{name}.npz", allow_pickle=False,
                            slots=slots, base=tone, opacity=alpha, **scores)
        board(folder / f"{name}.png", np.stack([r[:len(FAMILIES)] for r in rows], 1))
        if synthetic is None:
            report[name] = {k: v.tolist() for k, v in scores.items()}
        else:
            report[name] = {k: float(v.mean()) for k, v in scores.items()}
            report[name]["response_by_family"] = scores["response"].reshape(-1, len(FAMILIES)).mean(0).tolist()
        report[name]["fit_seconds"] = seconds
    return report


def run(root: Path, out: Path, device: str, seed: int, per_family: int, steps: int,
        probe: Path | None) -> None:
    config = json.loads((root / "run.json").read_text(encoding="utf-8"))
    runs = [r for r in config["runs"] if r["mode"] == "edit"]
    if not runs or [r["seed"] for r in runs] != config["seeds"]:
        raise ValueError("缺少完整的 S1 编辑组权重")
    for row in runs:
        verify(root / row["checkpoint"], row["sha256"])
    patches = None if probe is None else probes(probe)
    out.mkdir(parents=True, exist_ok=False)
    # 只固定 cuDNN 不覆盖 CUDA 双线性插值的反传，微小梯度差会改变最终选笔。
    torch.use_deterministic_algorithms(True)
    paper, target = samples(seed, per_family)
    np.savez_compressed(out / "scenes.npz", paper=paper, target=target)
    copy = np.broadcast_to(target[:, :1], target.shape)
    noop = measurements(copy, target, paper, paper)
    report = {
        "scene_seed": seed, "per_family": per_family, "families": FAMILIES, "factors": FACTORS,
        "target_sha256": sha256(target.tobytes()).hexdigest(), "steps": steps,
        "torch": torch.__version__, "numpy": np.__version__, "cuda": torch.version.cuda,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "noop_response": float(noop["response"].mean()), "noop_drift65": float(noop["drift65"].mean()),
        "runs": [],
    }
    for row in runs:
        model = StrokeNet()
        model.load_state_dict(torch.load(root / row["checkpoint"], weights_only=True, map_location="cpu"))
        model.to(device).eval()
        label = row["seed"]
        entry = {"seed": label, "sha256": row["sha256"]}
        entry["synthetic"] = compare(model, target[:, 0], out / f"val-{label}", device, steps,
                                     synthetic=(paper, target))
        if patches is not None:
            entry["probe"] = compare(model, patches, out / f"probe-{label}", device, steps)
        report["runs"].append(entry)
        print(label, {m: round(r["response"], 3) for m, r in entry["synthetic"].items()}, flush=True)
    if device == "cuda":
        report["peak_mib"] = torch.cuda.max_memory_allocated()/2**20
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="训练目录，含 run.json 和编辑组权重")
    parser.add_argument("out", type=Path)
    parser.add_argument("--probe", type=Path, help="可选：05 的 outputs/report/region-probe")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seed", type=int, default=4102)
    parser.add_argument("--per-family", type=int, default=24)
    parser.add_argument("--steps", type=int, default=240)
    args = parser.parse_args()
    if args.per_family < 1 or args.steps < 2 or args.seed < 0:
        parser.error("每类场景数须为正，至少 2 步，种子须非负")
    run(args.run, args.out, args.device, args.seed, args.per_family, args.steps, args.probe)
