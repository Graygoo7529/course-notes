"""E6.2：验证集素描的自动侧发提案。同一提示词、同一掩膜、同一噪声，只换几何草稿。"""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from portrait_studio.assets import Canvas, SPLIT_HASH
from portrait_studio.hairstyle import HairIntent, Proposal, draw_guide, parse_hair, propose, resolve_hair
from portrait_studio.studio import Studio
if __package__:
    from .evaluate_shapes import GUIDES, SEEDS, STRENGTH, composite, inpaint, load_inpaint
else:
    from evaluate_shapes import GUIDES, SEEDS, STRENGTH, composite, inpaint, load_inpaint


PROMPT = ("black and white graphite sketch portrait of an adult, dark shoulder length hair framing "
          "both cheeks down to the jaw, soft light, delicate pencil shading, on white paper")
METHODS = ("plain", "straight", "wave")
STUDY = {
    "straight": "两侧头发留到下巴，直发",
    "soft": "两侧头发留到下巴，轻微波浪",
    "wave": "两侧头发留到下巴，明显波浪",
    "late": "两侧头发留到下巴，耳下开始明显波浪",
    "short": "两侧头发留到唇线，直发",
    "short-soft": "两侧头发留到唇线，轻微波浪",
    "short-wave": "两侧头发留到唇线，明显波浪",
}


def profile(image: np.ndarray, proposal: Proposal) -> np.ndarray:
    """逐行记录左右侧发暗部重心；样本不足的行拒绝估计，不能记成零位移。"""
    head = proposal.anchors
    y0, y1 = round(head.eye_y-0.35*head.eye_span), round(head.chin-0.35*head.eye_span)
    gray = np.asarray(Image.fromarray(image).convert("L"), dtype=float)
    x = np.arange(gray.shape[1])
    ink = np.maximum(0, 160-gray)*proposal.mask
    regions = x < (head.left+head.right)*0.5
    curves = []
    for half in (regions, ~regions):
        weights = ink[y0:y1, half]
        mass = weights.sum(axis=1)
        curves.append(np.where(mass >= 500, (weights*x[half]).sum(axis=1)/mass.clip(min=1), np.nan))
    return np.stack(curves)


def wave_response(a: np.ndarray, b: np.ndarray, proposal: Proposal) -> dict:
    """把成图的直→卷位移投影到草稿的直→卷位移上，分开报告同向响应和偏离量。"""
    reference = profile(proposal.wave, proposal)-profile(proposal.straight, proposal)
    actual = profile(b, proposal)-profile(a, proposal)
    keep = np.isfinite(reference) & np.isfinite(actual)
    result: dict = {"valid_rows": float(keep.mean())}
    if keep.mean(axis=1).min() < 0.75:
        return result
    x, y = reference[keep], actual[keep]
    if np.mean(x*x) < 1:
        return result
    result.update(response=float(x@y/(x@x)), deviation_px=float(np.abs(x-y).mean()),
                  guide_shift_px=float(np.abs(x).mean()))
    return result


def evaluate(pipe, canvas: Canvas, proposal: Proposal, folder: Path, seed: int,
             guides: dict[str, np.ndarray]) -> dict:
    a = proposal.anchors
    y = np.indices(proposal.mask.shape)[0]
    gray = np.asarray(Image.fromarray(canvas.base).convert("L"))
    band = proposal.mask & (y > a.chin-120) & (y < a.chin-20) & (gray > 160)
    images = {}
    row: dict = {"seed": seed, "side_pixels": int(band.sum()), "methods": {}}
    for name, initial in guides.items():
        start = perf_counter()
        generated = inpaint(pipe, initial, proposal.mask, PROMPT, seed)
        record = {"filtered": generated is None, "seconds": perf_counter()-start}
        row["methods"][name] = record
        if generated is None:
            continue
        rgb = composite(canvas.base, generated, proposal.mask, proposal.lock)
        diff = (rgb != canvas.base).any(axis=2)
        if diff[~proposal.mask | proposal.lock].any():
            raise ValueError("允许区外或锁区内发生变化")
        record.update(changed=int(diff.sum()), outside=int(diff[~proposal.mask].sum()),
                      protected=int(diff[proposal.lock].sum()), sha256=sha256(rgb.tobytes()).hexdigest())
        image = Image.fromarray(rgb)
        if band.any():
            record["dark_pct"] = float(100*(np.asarray(image.convert("L"))[band] < 105).mean())
        image.save(folder/f"{name}-{seed}.png")
        images[name] = rgb
    if "straight" in images and "wave" in images:
        row["wave"] = wave_response(images["straight"], images["wave"], proposal)
    return row


def run(root: Path, baseline: Path, parser: Path, out: Path, *, previous: bool, drafts: bool,
        study: bool = False, guide: str | None = None, subject: str | None = None) -> None:
    from portrait_studio import media
    from portrait_studio.parsing import PARSER_SHA, load_parser, parse
    from portrait_studio.validation import portrait, validation_pairs

    requests = STUDY if study else ({"custom": guide} if guide is not None else {})
    intents: dict[str, HairIntent] = {name: parse_hair(text) for name, text in requests.items()}
    pairs = [p for p in validation_pairs(baseline) if (p.subject in GUIDES) == previous]
    if subject is not None:
        if guide is None:
            raise ValueError("--subject 只用于 --guide 单句试画")
        pairs = [p for p in pairs if p.subject == subject]
        if not pairs:
            raise ValueError("人物不在所选验证组内，原四位开发人物请加 --previous")
    out.mkdir(parents=True, exist_ok=False)
    source = json.loads((root/"report.json").read_text(encoding="utf-8"))
    hashes = {r["frame"]: r["rgb_sha256"] for r in source["rows"] if r["style"] == "pencil" and "edits" in r}
    net = load_parser(parser, "cuda")
    pipe = None if drafts else load_inpaint(baseline)
    rows: list[dict] = []
    report: dict = dict(prompt=PROMPT, strength=STRENGTH, steps=media.STEPS, guidance=media.GUIDANCE,
                        negative=media.NEGATIVE, revision=media.REVISION, parser=PARSER_SHA,
                        adapter=media.ADAPTERS["fs2k-1"], weight=media.WEIGHT, seeds=SEEDS, drafts=drafts,
                        group="previous" if previous else "other", rows=rows)
    if intents:
        report["requests"] = {k: {"text": requests[k], **asdict(v)} for k, v in intents.items()}
    for pair in pairs:
        frame = pair.subject
        studio = Studio(root/frame/"pencil")
        c = studio.canvas
        digest = sha256(c.base.tobytes()).hexdigest()
        if (digest != hashes.get(frame) or c.source["split_sha256"] != SPLIT_HASH
                or c.source["photo_sha256"] != pair.photo_sha256 or c.source["frame_id"] != frame
                or c.source["split"] != "val" or c.source["style"] != "pencil"):
            raise ValueError("验证画稿与照片不对应")
        labels = parse(net, portrait(pair.photo))
        row: dict = dict(frame=frame, base_sha256=digest, trials=[])
        rows.append(row)
        try:
            proposal = propose(c, labels)
            geometry = {k: resolve_hair(v, proposal.anchors, labels) for k, v in intents.items()}
        except ValueError as exc:
            row["rejected"] = str(exc)
        else:
            folder = out/frame
            folder.mkdir()
            row["anchors"] = asdict(proposal.anchors)
            for key in ("mask", "lock"):
                Image.fromarray(getattr(proposal, key)).save(folder/f"{key}.png")
            if geometry:
                row["geometry"] = {k: asdict(v) for k, v in geometry.items()}
                guides = {k: draw_guide(c.base, proposal, g) for k, g in geometry.items()}
                row["guides"] = {k: sha256(img.tobytes()).hexdigest() for k, img in guides.items()}
            else:
                guides = {"plain": c.base, "straight": proposal.straight, "wave": proposal.wave}
            for key, img in guides.items():
                if key != "plain":
                    Image.fromarray(img).save(folder/f"{key}.png")
            if pipe is not None:
                for seed in SEEDS:
                    row["trials"].append(evaluate(pipe, c, proposal, folder, seed, guides))
        print(frame, row.get("rejected", "ok"), flush=True)
        (out/"run.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--parser", type=Path, required=True)
    cli.add_argument("--previous", action="store_true", help="仅在 13 用过的四张上开发；默认其余验证人物")
    cli.add_argument("--drafts", action="store_true", help="只出候选草稿和掩膜，不运行扩散")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--study", action="store_true", help="七组语义草稿对照；不指定模式时复现第 14 章")
    mode.add_argument("--guide", help="单个中文提案，例如“两侧头发留到下巴，波浪强度70%”")
    cli.add_argument("--subject", help="配合 --guide 指定本组的一位验证人物")
    args = cli.parse_args()
    run(args.root, args.baseline, args.parser, args.out, previous=args.previous, drafts=args.drafts,
        study=args.study, guide=args.guide, subject=args.subject)
