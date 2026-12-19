"""核对语义侧发实验，导出原五列图例、配对统计和离线选稿页。无需再次加载扩散模型。"""

import argparse
from base64 import b64encode
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from portrait_studio.assets import Canvas, SPLIT_HASH, read_mask
from portrait_studio.hairstyle import Proposal, draw_guide, parse_hair, propose, resolve_hair
from portrait_studio.studio import Studio
if __package__:
    from .evaluate_sidehair import GUIDES, PROMPT, SEEDS, STUDY, profile
else:
    from evaluate_sidehair import GUIDES, PROMPT, SEEDS, STUDY, profile


EXAMPLES = ("m-024-01", "m-082-01", "m-063-01")


def thumbnail(rgb: np.ndarray) -> str:
    buffer = BytesIO()
    Image.fromarray(rgb).resize((200, 250), Image.Resampling.LANCZOS).save(buffer, "WEBP", quality=68)
    return "data:image/webp;base64," + b64encode(buffer.getvalue()).decode("ascii")


def review_onset(tips: dict[str, list[float]], cutoff: float, shifts: dict[str, tuple[float, float]]) -> dict:
    """第 18 章的离线反例：只看下段横移，和同时要求上段保持直，排序是否相同？"""
    eligible = [k for k, ends in tips.items() if min(ends) > cutoff]
    scores = {}
    for k in eligible:
        above, below = shifts[k]
        scores[k] = {"below": below, "below_minus_above": below-above}

    def pick(field: str) -> str | None:
        best = max((s[field] for s in scores.values()), default=0)
        winners = [k for k, s in scores.items() if s[field] == best and best > 0]
        return winners[0] if len(winners) == 1 else None

    return {"cutoff": cutoff, "tips": tips, "scores": scores,
            "below_only": pick("below"), "with_onset": pick("below_minus_above")}


def measure(c: Canvas, p: Proposal, onset: float, cutoff: float,
            images: dict[str, np.ndarray]) -> tuple[dict, dict]:
    """共用七路证据；保留第 16 章原指标，第 18 章单独按左右两侧筛查。"""
    head = p.anchors
    y, x = np.indices(p.mask.shape)
    bright = np.asarray(Image.fromarray(c.base).convert("L")) > 160
    band = p.mask & bright & (y > head.eye_y)
    left = x < p.mask.shape[1]/2

    def tip(key: str) -> list[float]:
        dark = band & (np.asarray(Image.fromarray(images[key]).convert("L")) < 105)
        sides = [y[dark & half] for half in (left, ~left)]
        if min(map(len, sides)) < 10:
            raise ValueError("没有足够的新增暗点估计长度")
        return [float(np.percentile(side, 95)) for side in sides]

    straight = profile(images["straight"], p)
    stop = int(np.ceil(onset))-round(head.eye_y-0.35*head.eye_span)
    if not 0 < stop < straight.shape[1]:
        raise ValueError("耳下起弯点不在测量窗中")
    tips = {k: tip(k) for k in images}
    stats = {long: float(np.mean(tips[long])-np.mean(tips[short])) for long, short in
             (("straight", "short"), ("soft", "short-soft"), ("wave", "short-wave"))}
    shifts = {}
    for name in images:
        # 短款缺少完整的耳下观测窗，未过长度筛查时不能把缺失当作零位移。
        if name not in ("soft", "wave", "late") and min(tips[name]) <= cutoff:
            continue
        shift = np.abs(profile(images[name], p)-straight)
        if not np.isfinite(shift).all():
            raise ValueError("缺少有效侧发重心，不能计作零位移")
        above, below = float(shift[:, :stop].mean()), float(shift[:, stop:].mean())
        shifts[name] = (above, below)
        if name in ("soft", "wave", "late"):
            stats[f"{name}_shift"] = float(shift.mean())
            stats[f"{name}_above"] = above
            stats[f"{name}_below"] = below
    return stats, review_onset(tips, cutoff, shifts)


def check(folder: Path, row: dict, c: Canvas, labels: np.ndarray, board: Image.Image) -> tuple[dict, list]:
    p = propose(c, labels)
    if row["anchors"] != asdict(p.anchors) or [t["seed"] for t in row["trials"]] != list(SEEDS):
        raise ValueError("几何参数或随机种子不一致")
    for k in ("mask", "lock"):
        np.testing.assert_array_equal(read_mask(folder/f"{k}.png"), getattr(p, k))
    entry: dict = {"base": thumbnail(c.base), "guides": {}, "images": {}, "geometry": row["geometry"]}
    guides = {}
    for name, text in STUDY.items():
        g = resolve_hair(parse_hair(text), p.anchors, labels)
        rgb = draw_guide(c.base, p, g)
        if asdict(g) != row["geometry"][name] or sha256(rgb.tobytes()).hexdigest() != row["guides"][name]:
            raise ValueError("中文、记录参数和重绘草稿不一致")
        with Image.open(folder/f"{name}.png") as image:
            np.testing.assert_array_equal(rgb, np.asarray(image))
        guides[name] = rgb
        entry["guides"][name] = thumbnail(rgb)
    onset = row["geometry"]["late"]["onset_y"]
    cutoff = (row["geometry"]["short"]["tip_y"] + p.anchors.chin)/2
    stop = int(np.ceil(onset))
    np.testing.assert_array_equal(guides["late"][:stop], guides["straight"][:stop])
    stats = []
    reviews = []
    for t in row["trials"]:
        seed = t["seed"]
        if set(t["methods"]) != set(STUDY):
            raise ValueError("缺少实验记录")
        images = {}
        for name, data in t["methods"].items():
            path = folder/f"{name}-{seed}.png"
            if data["filtered"]:
                if path.exists():
                    raise ValueError("过滤项不应有成图")
                continue
            with Image.open(path) as im:
                rgb = np.array(im)
            if sha256(rgb.tobytes()).hexdigest() != data["sha256"]:
                raise ValueError("成图不符合记录")
            fixed = ~p.mask | p.lock
            np.testing.assert_array_equal(rgb[fixed], c.base[fixed])
            images[name] = rgb
        entry["images"][seed] = {k: thumbnail(v) for k, v in images.items()}
        if len(images) == len(STUDY):
            measured, review = measure(c, p, onset, cutoff, images)
            stats.append({"seed": seed, **measured})
            reviews.append({"seed": seed, **review})
        else:
            reviews.append({"seed": seed, "filtered": sorted(set(STUDY)-set(images))})
        if seed == 42 and folder.name in EXAMPLES:
            line = (c.base, guides["straight"], images["straight"], guides["wave"], images["wave"])
            for i, pixels in enumerate(line):
                tile = Image.fromarray(pixels).resize((224, 280), Image.Resampling.LANCZOS)
                board.paste(tile, (12+i*232, 55+EXAMPLES.index(folder.name)*290))
    entry["stats"] = stats
    return entry, reviews


def export(portraits: Path, works: Path, dev: Path, other: Path, out: Path, font: str) -> None:
    manifest = json.loads((portraits/"run.json").read_bytes())
    subjects = {r["id"]: r["photo_sha256"] for r in manifest["subjects"]}
    board = Image.new("RGB", (1176, 931), "#f3efe8")
    draw = ImageDraw.Draw(board)
    for i, label in enumerate(("原素描", "直发草稿", "直发成图", "波浪草稿", "波浪成图")):
        draw.text((124+i*232, 28), label, font=ImageFont.truetype(font, 18), anchor="mm", fill="#343533")
    gallery: dict[str, dict] = {}
    results = {}
    reviews = {}
    for group, directory in (("other", other), ("previous", dev)):
        run = json.loads((directory/"run.json").read_bytes())
        if (run["group"] != group or run["drafts"] or run["prompt"] != PROMPT
                or run["parser"] != manifest["parser_sha256"]
                or {k: r["text"] for k, r in run["requests"].items()} != STUDY):
            raise ValueError("需要第 16 章的两组完整推理记录")
        cases: dict[str, list[dict]] = {}
        for row in run["rows"]:
            f = row["frame"]
            if (f not in subjects or f in gallery or not f.isascii() or not f.replace("-", "").isalnum()
                    or (f in GUIDES) != (group == "previous")):
                raise ValueError("人物或组别不匹配")
            c = Studio(works/f/"pencil").canvas
            if (c.source["split"] != "val" or c.source["split_sha256"] != SPLIT_HASH
                    or c.source["photo_sha256"] != subjects[f] or c.source["frame_id"] != f
                    or sha256(c.base.tobytes()).hexdigest() != row["base_sha256"]):
                raise ValueError("验证人物或底稿不匹配")
            if "rejected" in row:
                gallery[f] = {"rejected": row["rejected"], "base": thumbnail(c.base)}
                reviews[f] = {"group": group, "rejected": row["rejected"]}
                continue
            with Image.open(portraits/f/"labels.png") as im:
                labels = np.array(im)
            gallery[f], trials = check(directory/f, row, c, labels, board)
            reviews[f] = {"group": group, "trials": trials}
            cases[f] = gallery[f]["stats"]
        paired = [trials for trials in cases.values() if trials]
        summary = {}
        if paired:
            for k in paired[0][0]:
                if k != "seed":
                    summary[k] = float(np.mean([np.mean([r[k] for r in trials]) for trials in paired]))
        count = sum(map(len, paired))
        results[group] = {"cases": cases, "means": summary, "pairs": count, "people": len(paired)}
        print(group, count, summary)
    if set(gallery) != set(subjects) or not all(gallery[f].get("stats") for f in EXAMPLES):
        raise ValueError("人物清单或图例不完整")
    out.mkdir(parents=True, exist_ok=False)
    board.save(out/"guides.png")
    (out/"metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False), "utf-8")
    (out/"review.json").write_text(json.dumps(reviews, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")
    payload = json.dumps({"people": gallery, "texts": STUDY}, ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("guides.html").read_text("utf-8")
    (out/"index.html").write_text(template.replace("__GALLERY__", payload), "utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("portraits", "works", "dev", "other", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--font", default="msyh.ttc")
    export(**vars(cli.parse_args()))
