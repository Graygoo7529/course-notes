"""从中文预测发区与方向，在独立目录试画。默认只出草稿，可选本地 SD，不回写原作。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from portrait_studio.assets import Canvas, SPLIT_HASH
from portrait_studio.drawing import Stroke, render, scale_width
from portrait_studio.parsing import PARSER_SHA
from portrait_studio.stroke_data import strokes
from portrait_studio.stroke_io import verify
from portrait_studio.studio import Studio
from portrait_studio.structure import StructureNet
from portrait_studio.validation import PAIRS_HASH
if __package__:
    from .evaluate_sidehair import PROMPT, composite, inpaint, load_inpaint
    from .prepare_structure import features
    from .structure_text import FRESH, NEGATIVE, STUDY, encode
    from .train_brush import Brush
    from .train_structure import expand_controls, load_text, predict, readout
else:
    from evaluate_sidehair import PROMPT, composite, inpaint, load_inpaint
    from prepare_structure import features
    from structure_text import FRESH, NEGATIVE, STUDY, encode
    from train_brush import Brush
    from train_structure import expand_controls, load_text, predict, readout


CASES = {"straight": STUDY["straight"], "wave": STUDY["wave"], "held": STUDY["short-soft"],
         "late": FRESH[0][3], "negated": NEGATIVE[0][0], "metaphor": FRESH[1][0]}


def restore(folder: Path, model: torch.nn.Module, key: str, name: str, seed: int) -> dict:
    report = json.loads((folder/"run.json").read_bytes())
    record = next(r for r in report["runs"] if r[key] == name and r["seed"] == seed)
    path = folder/f"{name}-{seed}.pt"
    verify(path, record["sha256"])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return report


def pen_layer(brush: Brush, field: torch.Tensor) -> tuple[Stroke, ...]:
    """用四次平移采样减轻网格印迹。位置按分辨率还原，笔宽和墨量用统一铅笔配方。"""
    offsets = ((0, 0), (1, 4), (2, 2), (3, 6))
    batch = torch.stack([F.pad(field, (0, dx, 0, dy))[:, dy:, dx:] for dx, dy in offsets])
    slots = brush(batch).detach().cpu().numpy()
    layer = []
    for scene, (dx, dy) in zip(slots, offsets, strict=True):
        for line in strokes(scene):
            path = tuple(((x+dx)*4, (y+dy)*4) for x, y in line.points)
            layer.append(Stroke(f"{dx}:{line.id}", path, line.width*1.25, 0.32))
    return tuple(layer)


def drawing_parts(base: np.ndarray, field: torch.Tensor, mask: np.ndarray,
                  brush: Brush) -> tuple[np.ndarray, np.ndarray, tuple[Stroke, ...]]:
    h, w = mask.shape
    mass = cv2.resize(field[0].cpu().numpy(), (w, h))
    shade = (mass*mask)[..., None]
    paper = np.rint(base*(1-shade)+np.minimum(base, 124)*shade).astype(np.uint8)
    inside = mask & (mass >= 0.45)
    return paper, inside, pen_layer(brush, field)


def draw(base: np.ndarray, field: torch.Tensor, mask: np.ndarray, brush: Brush) -> tuple[np.ndarray, np.ndarray]:
    paper, inside, layer = drawing_parts(base, field, mask, brush)
    original = render(paper, layer, writable=inside)
    thin = render(paper, scale_width(layer, 0.65), writable=inside)
    return original, thin


def subjects(works: Path, portraits: Path, subject: str | None) -> list[dict]:
    manifest = json.loads((portraits/"run.json").read_bytes())
    if (manifest["split_sha256"] != SPLIT_HASH or manifest["parser_sha256"] != PARSER_SHA
            or manifest["pairs_sha256"] != PAIRS_HASH):
        raise ValueError("需要已登记的验证组解析记录")
    source = json.loads((works/"report.json").read_bytes())
    hashes = {r["frame"]: r["rgb_sha256"] for r in source["rows"] if r["style"] == "pencil" and "edits" in r}
    people = [{**v, "base_digest": hashes.get(v["id"])} for v in manifest["subjects"]
              if subject is None or v["id"] == subject]
    if not people or len({p["id"] for p in people}) != len(people):
        raise ValueError("验证人物缺失或重复")
    return people


def original(works: Path, portraits: Path, person: dict) -> tuple[Canvas, np.ndarray]:
    f = person["id"]
    if not f.isascii() or not f.replace("-", "").isalnum():
        raise ValueError("人物标识无效")
    c = Studio(works/f/"pencil").canvas
    if (c.source["split"] != "val" or c.source["frame_id"] != f or c.source["style"] != "pencil"
            or c.source["split_sha256"] != SPLIT_HASH or sha256(c.base.tobytes()).hexdigest() != person["base_digest"]
            or c.source["photo_sha256"] != person["photo_sha256"] or c.source["parser_sha256"] != PARSER_SHA):
        raise ValueError("输入作品或照片不匹配")
    with Image.open(portraits/f/"labels.png") as im:
        labels = np.array(im)
    if labels.shape != c.lock.shape or labels.dtype != np.uint8 or labels.max() >= 19:
        raise ValueError("需要与底稿同尺寸的 19 类照片解析图")
    return c, labels


def side_window(c: Canvas, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """仅根据当前人物预留同一侧发窗口，不调用教师曲线或从目标反推掩膜。"""
    x, head, allowed = features(np.asarray(Image.fromarray(c.base).convert("L")), labels)
    y, xx = np.indices(labels.shape)
    d = head.eye_span
    mask = (allowed & ~c.lock & (y >= head.crown) & (y < head.chin+0.23*d)
            & (xx > head.left-0.86*d) & (xx < head.right+0.86*d))
    return x, mask


@torch.inference_mode()
def run(works: Path, portraits: Path, text: Path, net: Path, pen: Path, out: Path, models: Path,
        baseline: Path | None, subject: str | None, request: str | None, mode: str, seed: int,
        probe: Path | None = None) -> None:
    if request is not None and not 1 <= len(request.strip()) <= 100:
        raise ValueError("请输入 1～100 字的侧发设计要求")
    plan = {"custom": request} if request is not None else CASES
    structure, brush = StructureNet(), Brush()
    info = restore(net, structure, "mode", mode, seed)
    pen_info = restore(pen, brush, "name", "supervised", seed)
    if pen_info["data_sha256"] != info["data_sha256"]:
        raise ValueError("结构与笔画训练的目标版本不同")
    verify(text/"text.json", info["text_sha256"])
    if probe is None:
        encoding = encode(models, info["encoder"], list(plan.values()), "cuda")
        vectors = load_text(text, info["encoder"], "cuda", factorized=info.get("factorized", False),
                            custom=encoding)["custom"]
    else:
        if __package__:
            from .plan_structure import REVISION, representations
        else:
            from plan_structure import REVISION, representations
        if not info.get("factorized"):
            raise ValueError("语言读出层需要三因子结构模型")
        probe_info = json.loads((probe/"probe.json").read_bytes())
        if probe_info["revision"] != REVISION:
            raise ValueError("语言模型版本不一致")
        weights = probe/"contrast.pt"
        verify(weights, probe_info["runs"]["contrast"]["sha256"])
        params = torch.load(weights, weights_only=True, map_location="cpu")
        encoding = representations(models, list(plan.values()), "cuda")
        vectors = expand_controls(readout(params, encoding)).cuda()
    people = subjects(works, portraits, subject)
    if any(out.resolve().is_relative_to(root.resolve()) for root in (works, portraits)):
        raise ValueError("实验输出不能写入原作品或解析目录")
    out.mkdir(parents=True, exist_ok=False)
    pipe = load_inpaint(baseline) if baseline is not None else None
    structure.cuda()
    brush.cuda()
    rows = []
    report = dict(encoder=info["encoder"] if probe is None else "qwen-contrast", mode=mode, seed=seed,
                  factorized=info.get("factorized", False), prompts=plan,
                  diffusion_seed=42 if pipe is not None else None, rows=rows)
    for person in people:
        f = person["id"]
        c, labels = original(works, portraits, person)
        row: dict = {"frame": f, "cases": {}}
        rows.append(row)
        try:
            x, mask = side_window(c, labels)
        except ValueError as exc:
            row["rejected"] = str(exc)
        else:
            folder = out/f
            folder.mkdir()
            Image.fromarray(mask).save(folder/"mask.png")
            designs = predict(structure, torch.tensor(x[None], device="cuda"), vectors)[0]
            np.save(folder/"fields.npy", designs.cpu().numpy())
            for name, field in zip(plan, designs, strict=True):
                draft, thin = draw(c.base, field, mask, brush)
                record = {"thinned_pixels": int(np.any(draft != thin, axis=-1).sum())}
                row["cases"][name] = record
                for suffix, rgb in (("draft", draft), ("thin", thin)):
                    np.testing.assert_array_equal(rgb[~mask], c.base[~mask])
                    Image.fromarray(rgb).save(folder/f"{name}-{suffix}.png")
                if pipe is not None:
                    generated = inpaint(pipe, draft, mask, PROMPT, 42)
                    record["filtered"] = generated is None
                    if generated is None:
                        continue
                    rgb = composite(c.base, generated, mask, c.lock)
                    np.testing.assert_array_equal(rgb[~mask], c.base[~mask])
                    record["sha256"] = sha256(rgb.tobytes()).hexdigest()
                    Image.fromarray(rgb).save(folder/f"{name}-result.png")
        print(f, row.get("rejected", "ok"), flush=True)
        (out/"run.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("works", "portraits", "text", "net", "pen", "out"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--models", type=Path, default=Path("checkpoints"))
    cli.add_argument("--baseline", type=Path, help="仅显式提供 05 资产目录时执行扩散")
    cli.add_argument("--probe", type=Path, help="可选，换用本地 Qwen 对比句读出层，不更新结构权重")
    cli.add_argument("--subject")
    cli.add_argument("--request", help="只输入侧发要求，原句会写到本机实验日志")
    cli.add_argument("--mode", choices=["G1", "G2", "G3"], default="G2")
    cli.add_argument("--seed", type=int, default=42)
    run(**vars(cli.parse_args()))
