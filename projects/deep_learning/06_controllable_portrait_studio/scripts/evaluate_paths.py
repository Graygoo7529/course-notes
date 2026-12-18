"""M5：固定 StrokeNet、分层拟合和原始短线，对照是否连接、如何连接。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from portrait_studio.drawing import Stroke, render, scale_width
from portrait_studio.assets import SPLIT_HASH
from portrait_studio.paths import connections, join, render_profiles
from portrait_studio.stroke_data import SIDE, errors, strokes
from portrait_studio.stroke_io import board, verify
from portrait_studio.strokenet import StrokeNet
from portrait_studio.tone_data import FACTORS, FAMILIES, scene_layers
from portrait_studio.tone_fit import METHODS, fit_batches, prepare_inputs
from portrait_studio.studio import Studio

if __package__:
    from .check_portraits import hair_patch
else:
    from check_portraits import hair_patch


def sample_points(line: Stroke) -> np.ndarray:
    """沿真值路径约每像素取一点，使用可见区内部的中心线样本。"""
    points = np.array(line.points)
    samples = np.concatenate([np.linspace(a, b, max(1, int(np.ceil(np.linalg.norm(a-b)))), endpoint=False)
                              for a, b in zip(points[:-1], points[1:], strict=True)])
    return samples[((samples >= 1) & (samples < SIDE-1)).all(1)]


def match_truth(lines: tuple[Stroke, ...], paths: list[np.ndarray]) -> list[int | None]:
    """只作事后诊断。以短线中部三个点到各真值轨迹的平均最近距离判定归属，歧义单列。"""
    if not lines or not paths:
        return [None]*len(lines)
    ends = np.asarray([line.points for line in lines])
    t = np.array([0.25, 0.5, 0.75])[None, :, None]
    middle = ends[:, :1]*(1-t) + ends[:, 1:]*t
    scores = []
    for path in paths:
        d = middle[:, :, None, :] - path[None, None, :, :]
        scores.append(np.sqrt(np.min(np.sum(d*d, axis=-1), axis=2)).mean(1))
    result = []
    for row in np.stack(scores, axis=1):
        order = np.argsort(row)
        best = row[order[0]]
        clear = len(order) == 1 or row[order[1]]-best >= 0.5
        result.append(int(order[0]) if best <= 2 and clear else None)
    return result


def compare(lines: tuple[Stroke, ...], paper: np.ndarray, target: np.ndarray, true_paper: np.ndarray,
            truth: tuple[Stroke, ...]) -> tuple[dict, np.ndarray]:
    paths = [points for s in truth if len(points := sample_points(s))]
    owners = match_truth(lines, paths)
    x, y = np.floor(np.concatenate(paths)).astype(int).T
    reference_ink = true_paper[y, x].astype(float) - target[1, y, x]
    visible = reference_ink >= 10
    if not visible.any():
        raise ValueError("没有可评价的中心线墨迹")
    rows = {}
    panels = [target[0], target[1]]
    tangent = connections(lines, tangent=True)
    variants = {"independent": [], "distance": connections(lines, tangent=False),
                "tangent": tangent, "profile": tangent, "overlap": tangent}
    for name, links in variants.items():
        pairs = [(owners[a//2], owners[b//2]) for a, b in links]
        known = [(a, b) for a, b in pairs if a is not None and b is not None]
        if name in ("profile", "overlap"):
            images = render_profiles(paper, lines, links, FACTORS, preserve_overlap=name == "overlap")
        else:
            merged = join(lines, links)
            images = np.stack([render(paper, scale_width(merged, k)) for k in FACTORS])
        mae, delta = errors(images[None], target[None])
        # 相对各自底色比较：真值缩细图的可见墨迹至少恢复一半。仅为覆盖代理。
        ink = paper[y, x].astype(float) - images[1, y, x]
        panels.append(images[1])
        rows[name] = {
            "links": len(links), "assigned": len(known), "wrong": sum(a != b for a, b in known),
            "recon": float(mae[0, 0]), "response": float(delta[0, -2:].mean()),
            "gap": float((ink[visible] < reference_ink[visible]*0.5).mean()),
        }
    return rows, np.stack(panels)


def compare_portraits(root: Path, out: Path) -> None:
    """复核 09 保存的固定人像发块。不对无编辑真值的真实稿计算响应误差。"""
    config = json.loads((root/"checks.json").read_text(encoding="utf-8"))
    patches = []
    ids = config["patch_ids"]
    for subject in ids:
        if not subject.isascii() or not subject.replace("-", "").isalnum():
            raise ValueError("人物编号无效")
        studio = Studio(root/subject/"fs2k-1")
        source = studio.canvas.source
        region, patch = hair_patch(studio)
        if (source["split"] != "val" or source["split_sha256"] != SPLIT_HASH
                or source["frame_id"] != subject or not region["accepted"]):
            raise ValueError("验证发块来源不符")
        patches.append(patch)
    rows = []
    for run in config["strokes"]:
        name, seed = run["method"], run["seed"]
        if name not in ("norm_budget", "norm_soft"):
            continue
        if type(seed) is not int:
            raise ValueError("种子无效")
        with np.load(root/f"{name}-{seed}.npz") as d:
            records = zip(d["slots"], d["base"], d["opacity"], patches, run["recon"], strict=True)
            for i, (slots, base, ink, target, reference) in enumerate(records):
                lines = strokes(slots, ink)
                links = connections(lines, tangent=True)
                views = [render(base, lines), render(base, join(lines, links))]
                views.extend(render_profiles(base, lines, links, (1.,), preserve_overlap=keep)[0]
                             for keep in (False, True))
                mae = np.abs(np.stack(views).astype(float)-target).mean((1, 2))
                if abs(mae[0]-reference) > 1e-6:
                    raise ValueError("人像顺序或已保存笔层与重建记录不符")
                rows.append(dict(frame=ids[i], method=name, seed=seed, metrics=mae.tolist()))
    if not rows:
        raise ValueError("需要带有 S1 局部拟合记录的验证工程")
    (out/"portraits.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")


def run(root: Path, out: Path, count: int, device: str, scene_seed: int = 4103) -> None:
    cfg = json.loads((root / "run.json").read_text(encoding="utf-8"))
    models = [r for r in cfg["runs"] if r["mode"] == "edit"]
    if not models or [r["seed"] for r in models] != cfg["seeds"]:
        raise ValueError("缺少完整 S1 权重")
    out.mkdir(parents=True, exist_ok=False)
    torch.use_deterministic_algorithms(True)
    scenes = list(scene_layers(scene_seed, count))
    targets = np.stack([[render(base, scale_width(layer, k)) for k in FACTORS] for base, layer in scenes])
    gray = torch.tensor(targets[:, 0], device=device)/255
    report = {"seed": scene_seed, "per_family": count, "families": FAMILIES,
              "sha256": sha256(targets.tobytes()).hexdigest(), "runs": []}
    for record in models:
        seed = record["seed"]
        if type(seed) is not int or seed < 0:
            raise ValueError("种子无效")
        path = root / f"edit-{seed}.pt"
        verify(path, record["sha256"])
        model = StrokeNet()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model.to(device).eval()
        initial, bases = prepare_inputs(model, gray)
        base, ink, norm = METHODS["norm_budget"]
        slots, paper, alpha = fit_batches(initial[norm], gray, bases[base], learn_base=base == "joint",
                                         ink=ink, steps=240)
        np.savez_compressed(out / f"layers-{seed}.npz", slots=slots, base=paper, opacity=alpha)
        rows, panels = [], []
        for i, (true_paper, truth) in enumerate(scenes):
            result, panel = compare(strokes(slots[i], alpha[i]), paper[i], targets[i], true_paper, truth)
            rows.append(result)
            panels.append(panel)
        board(out / f"comparison-{seed}.png", np.stack(panels[:8]))
        report["runs"].append({"seed": seed, "checkpoint_sha256": record["sha256"], "rows": rows})
        print(seed, {m: round(float(np.mean([row[m]["response"] for row in rows])), 4) for m in rows[0]})
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--per-family", type=int, default=24)
    parser.add_argument("--scene-seed", type=int, choices=(4103, 4104), default=4103)
    parser.add_argument("--portraits", type=Path, help="09 中含 checks.json 和已拟合发块的副本目录")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.per_family <= 0:
        parser.error("每类至少一个场景")
    run(args.run, args.out, args.per_family, args.device, args.scene_seed)
    if args.portraits:
        compare_portraits(args.portraits, args.out)
