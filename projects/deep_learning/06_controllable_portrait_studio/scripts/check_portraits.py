"""用 M3 的画稿与 M4 的选区复核连续中文编辑，选取 M5 的固定诊断块。原作品只读。"""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from portrait_studio.assets import SPLIT_HASH
from portrait_studio.planning import Layer, Plan
from portrait_studio.studio import Studio
from portrait_studio.stroke_data import SIDE
from portrait_studio.stroke_io import board, verify


SEQUENCE = (
    ("头发画160笔排线", Plan(0, "build", 160)),
    ("头发再加20笔，别变粗", Plan(1, "add", 20)),
    ("把这些发丝画细35%，位置和间距别变，眼睛锁住", Plan(2, "width", 0.65)),
    ("再轻一点", Plan(3, "pressure", 0.8)),
)


def replay(original: Studio, out: Path) -> dict:
    """以同一底图和选区新建实验副本；验证计划、参数、保护区和撤销。"""
    studio = Studio.create(out, original.canvas)
    if studio.bank != original.bank:
        raise ValueError("重建的候选笔库与原始版本不同")
    checks = []
    for text, expected in SEQUENCE:
        candidate = studio.preview_text(text, expected.base_revision)
        if Plan(**candidate["plan"]) != expected:
            raise ValueError(f"解析与预期计划不一致：{text}")
        checks.append(candidate["checks"])
        studio.confirm(candidate["id"])
    new = Studio(out)
    image = new.current_image()
    fixed = new.canvas.lock | ~new.canvas.hair
    np.testing.assert_array_equal(image[fixed], original.canvas.base[fixed])
    if new.undo() != 3:
        raise ValueError("撤销未回到缩细版")
    new.checkout(4)
    np.testing.assert_array_equal(new.current_image(), image)
    versions = new.status()["versions"]
    layers = [Layer(v["count"], v["width_scale"], v["pressure_scale"]) for v in versions]
    if layers != [Layer(), Layer(160), Layer(180), Layer(180, 0.65), Layer(180, 0.65, 0.8)]:
        raise ValueError("非目标参数发生变化")
    return {"checks": checks, "undo_verified": True}


def hair_patch(studio: Studio) -> tuple[dict, np.ndarray]:
    """最大可写覆盖 64×64 方窗；并列取行优先首块。只诊断整块，不贴回作品。"""
    c = studio.canvas
    mask = c.hair & ~c.lock
    integral = np.pad(mask, ((1, 0), (1, 0))).cumsum(0, dtype=np.int64).cumsum(1)
    n = SIDE
    area = integral[n:, n:] - integral[:-n, n:] - integral[n:, :-n] + integral[:-n, :-n]
    y, x = map(int, np.unravel_index(area.argmax(), area.shape))
    coverage = float(area[y, x]) / n**2
    patch = np.asarray(Image.fromarray(c.base[y:y+n, x:x+n]).convert("L"))
    return {"x": x, "y": y, "coverage": coverage, "accepted": coverage >= 0.90}, patch


def paired_effects(cfg: dict, style: str) -> dict:
    """E4 仅配对未过滤的两端。先在每人内求差值均值，再对人物等权平均。"""
    recipes = cfg["diffusion"]["recipes"]
    keys = {}
    for bits in product((0, 1), repeat=3):
        item = dict(initial=style if bits[0] else "gan", prompt=style if bits[1] else "neutral",
                    adapter=style if bits[2] else None)
        keys[bits] = next(key for key, recipe in recipes.items() if recipe == item)
    rows = cfg["subjects"][:4]
    result = {"cells": len(rows)*8, "accepted": sum(not r["renders"][k]["filtered"]
                                                   for r in rows for k in keys.values())}
    for axis, factor in enumerate(("initial", "prompt", "adapter")):
        people = []
        pairs = 0
        for row in rows:
            diffs = []
            for bits, key in keys.items():
                if bits[axis]:
                    continue
                on = bits[:axis] + (1,) + bits[axis+1:]
                a, b = row["renders"][key], row["renders"][keys[on]]
                if not a["filtered"] and not b["filtered"]:
                    diffs.append(b["foreground_span"] - a["foreground_span"])
            if diffs:
                pairs += len(diffs)
                people.append(float(np.mean(diffs)))
        result[factor] = {"pairs": pairs, "people": len(people),
                          "delta_foreground_span": float(np.mean(people)) if people else None}
    return result


def diagnose(root: Path, out: Path, patches: np.ndarray, device: str) -> list[dict]:
    """只拟合局部独有的笔画，冻结编辑组网络。旧稿没有正确改宽答案。"""
    import torch
    from portrait_studio.strokenet import StrokeNet
    from portrait_studio.tone_data import repaint
    from portrait_studio.tone_fit import METHODS, fit_batches, prepare_inputs

    config = json.loads((root / "run.json").read_text(encoding="utf-8"))
    runs = [r for r in config["runs"] if r["mode"] == "edit"]
    if not runs or [r["seed"] for r in runs] != config["seeds"]:
        raise ValueError("缺少完整的 S1 编辑组权重")
    torch.use_deterministic_algorithms(True)
    gray = torch.tensor(patches, device=device)/255
    report = []
    for run in runs:
        seed = run["seed"]
        if type(seed) is not int or seed < 0:
            raise ValueError("训练种子须为非负整数")
        path = root / f"edit-{seed}.pt"
        verify(path, run["sha256"])
        model = StrokeNet()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model.to(device).eval()
        initial, bases = prepare_inputs(model, gray)
        panels = [patches[:, None]]
        for name in ("white", "norm_ink", "norm_budget", "norm_soft", "locked_soft"):
            base, ink, norm = METHODS[name]
            pred, paper, opacity = fit_batches(initial[norm], gray, bases[base], learn_base=base == "joint",
                                               ink=ink, steps=240)
            images = repaint(pred, paper, opacity)
            np.savez_compressed(out / f"{name}-{seed}.npz", slots=pred, base=paper, opacity=opacity)
            delta = images[:, 1].astype(float) - images[:, 0]
            if np.any(delta < 0):
                raise ValueError("缩细时出现变暗像素")
            report.append({
                "seed": seed, "checkpoint_sha256": run["sha256"], "method": name,
                "active": pred[..., 6].sum((1, 2, 3)).tolist(),
                "recon": np.abs(images[:, 0].astype(float)-patches).mean((1, 2)).tolist(),
                "lightening65": delta.mean((1, 2)).tolist(),
            })
            panels.append(images[:, :2])
        board(out / f"patches-{seed}.png", np.concatenate(panels, 1))
    return report


def check(root: Path, out: Path, strokes: Path | None, device: str) -> None:
    cfg = json.loads((root / "run.json").read_text(encoding="utf-8"))
    if cfg["split_sha256"] != SPLIT_HASH:
        raise ValueError("不是已登记的验证划分")
    if not cfg["subjects"] or len(cfg["subjects"]) != cfg["requested"]:
        raise ValueError("生成实验未完整结束，不能缩小分母")
    if strokes is not None and cfg["media"] == "off":
        raise ValueError("M5 诊断需要 --media studio 或 factorial 的 FS2K-1 稿")
    out.mkdir(parents=True, exist_ok=False)
    results, ids, patches = [], [], []
    for row in cfg["subjects"]:
        subject = row["id"]
        if not re.fullmatch(r"[fm]1?-\d{3}-01", subject):
            raise ValueError("验证人物编号不符")
        for route in (["gan"] if cfg["media"] == "off" else ["gan", "fs2k-1"]):
            result = {"id": subject, "route": route}
            results.append(result)
            info = row["regions"].get(route)
            if not info or not info["ready"]:
                result["skip"] = "filtered" if not info else "region"
                continue
            studio = Studio(root / subject / f"{route}-studio")
            source = studio.canvas.source
            if (source["frame_id"] != subject or source["route"] != route or source["split"] != "val"
                    or source["split_sha256"] != SPLIT_HASH
                    or sha256(studio.canvas.base.tobytes()).hexdigest() != row["rgb_sha256"][route]):
                raise ValueError("画稿与分区记录不匹配")
            if route == "fs2k-1":
                region, patch = hair_patch(studio)
                result["patch"] = region
                if region["accepted"]:
                    ids.append(subject)
                    patches.append(patch)
            try:
                result.update(replay(studio, out / subject / route))
            except ValueError as exc:
                result["failure"] = str(exc)
    report = {"script": [t for t, _ in SEQUENCE], "trials": results, "patch_ids": ids}
    if cfg["media"] == "factorial":
        report["effects"] = {style: paired_effects(cfg, style) for style in ("watercolor", "comic")}
    if patches and strokes is not None:
        report["strokes"] = diagnose(strokes, out, np.stack(patches), device)
    (out / "checks.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                    encoding="utf-8")
    print(f"{sum('checks' in t for t in results)}/{len(results)} complete; {len(ids)} eligible patches")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--strokes", type=Path, help="可选：S1 训练包，启用 FS2K-1 发区诊断")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = cli.parse_args()
    check(args.run, args.out, args.strokes, args.device)
