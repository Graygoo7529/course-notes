"""只读复核第 26 章：正常网点、错位网点和不查纹理。同人放射底作反例，不产生编辑权限。"""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageFilter

from portrait_studio import refinement
from portrait_studio.art import Direction
from portrait_studio.parsing import layer_masks, load_parser, parse
from portrait_studio.studio import Studio
from portrait_studio.validation import portrait, validation_pairs


def compare(net, photo: Image.Image, labels: np.ndarray, studio: Studio, direction: Direction) -> dict:
    canvas = studio.canvas
    image = Image.fromarray(canvas.base)
    direct = parse(net, image)
    mixed = parse(net, Image.blend(photo, image, canvas.source["mix"]))
    _, lock, trusted, _ = layer_masks(image, labels, direct, mixed)
    np.testing.assert_array_equal(trusted, canvas.background)
    np.testing.assert_array_equal(lock, canvas.lock)
    wide = np.asarray(Image.fromarray((labels == 0).astype(np.uint8)).filter(ImageFilter.MinFilter(17)), bool)
    if not wide.any():
        raise ValueError("没有可比较的原照背景")
    args = image, direction, labels, mixed, direct, trusted, lock
    aligned = refinement.review_paper(*args)
    # 仅在本离线进程临时替换被测项，几何、阈值、连通性均走原算子。不把实验开关带入画室。
    pattern = refinement._comic_paper
    with patch.object(refinement, "_comic_paper", lambda x, y, k: np.roll(pattern(x, y, k), 10, axis=1)):
        shifted = refinement.review_paper(*args)
    with patch.object(refinement, "dot_evidence", return_value=np.ones_like(labels)):
        unfiltered = refinement.review_paper(*args)
    if np.any((aligned | shifted) & ~unfiltered) or np.any(unfiltered & (lock | trusted | canvas.hair)):
        raise ValueError("候选范围不符合约束")
    return {key: {"extra": int(mask.sum()), "coverage": float(((trusted & ~lock) | mask)[wide].mean())}
            for key, mask in (("aligned", aligned), ("shifted", shifted), ("no_texture_check", unfiltered))}


def check(root: Path, baseline: Path, parser: Path) -> dict:
    report = json.loads((root/"report.json").read_bytes())
    if report["source"] != "val":
        raise ValueError("只使用第 23 章的验证集记录")
    keys = ("poster", "rays")
    records = {(r["frame"], r["key"]): r for r in report["rows"] if r["key"] in keys}
    net = load_parser(parser, "cuda")
    rows, skipped = {}, []
    for pair in validation_pairs(baseline)[:6]:
        name = pair.subject
        if any(records[name, k]["filtered"] for k in keys):
            skipped.append(name)
            continue
        poster, rays = (Studio(root/name/k) for k in keys)
        a, b = poster.canvas.source, rays.canvas.source
        for k, studio in zip(keys, (poster, rays), strict=True):
            c = studio.canvas
            if (c.source["photo_sha256"] != pair.photo_sha256
                    or sha256(c.base.tobytes()).hexdigest() != records[name, k]["final"]):
                raise ValueError("原照或成图与记录不一致")
        direction = Direction(**a["direction"])
        if (direction.texture != "dots" or replace(direction, texture="rays").settings() != b["direction"]
                or any(a[k] != b[k] for k in ("style", "seed", "mix", "strength", "weight", "steps", "guidance",
                                               "prompt", "negative", "adapter_sha256", "parser_sha256", "generator_sha256"))):
            raise ValueError("需要仅改变底纹的同人对照")
        photo = portrait(pair.photo)
        labels = parse(net, photo)
        # 两张都拿同一份网点模板查询。放射底不会在真实画室触发本功能。
        rows[name] = {k: compare(net, photo, labels, studio, direction)
                      for k, studio in zip(keys, (poster, rays), strict=True)}
    if not rows:
        raise ValueError("没有共同有效样例")
    summary = {}
    for k in keys:
        summary[k] = {mode: {"extra_pixels": sum(r[k][mode]["extra"] for r in rows.values()),
                             "mean_coverage": mean(r[k][mode]["coverage"] for r in rows.values())}
                      for mode in ("aligned", "shifted", "no_texture_check")}
    return {"skipped": skipped, "rows": rows, "summary": summary}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "baseline", "parser", "out"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    result = check(args.root, args.baseline, args.parser)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(result["summary"])
