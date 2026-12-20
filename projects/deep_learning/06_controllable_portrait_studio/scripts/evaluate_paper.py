"""重放第 23 章的网点稿。普通和补充选区各自从 V0 预览，模拟同意后确认、重开与撤销。"""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from portrait_studio.application import Workshop
from portrait_studio.art import Direction
from portrait_studio.feedback import emphasis
from portrait_studio.parsing import DETAILS, layer_masks, load_parser, parse
from portrait_studio.refinement import review_paper
from portrait_studio.studio import Studio
from portrait_studio.validation import Pair, portrait
if __package__:
    from .evaluate_direction import inputs
else:
    from evaluate_direction import inputs


def run(root: Path, out: Path, baseline: Path, parser: Path, public: Path | None) -> None:
    data = json.loads((root/"report.json").read_bytes())
    if data["source"] != ("public" if public else "val"):
        raise ValueError("来源不符")
    sources = dict(inputs(baseline, public))
    net = load_parser(parser, "cuda")
    out.mkdir(parents=True, exist_ok=False)
    app = Workshop(out)
    rows, filtered = {}, []
    for r in data["rows"]:
        if r["key"] != "poster":
            continue
        name = r["frame"]
        source = sources[name]
        if r["filtered"]:
            filtered.append(name)
            continue
        old = Studio(root/name/"poster")
        c = old.canvas
        if isinstance(source, Pair):
            photo, digest = portrait(source.photo), source.photo_sha256
        else:
            photo, digest = source.image, source.source["aligned_rgb_sha256"]
        if (digest != c.source.get("photo_sha256", c.source.get("aligned_rgb_sha256"))
                or sha256(c.base.tobytes()).hexdigest() != r["final"]):
            raise ValueError("原照或画稿摘要不一致")
        image = Image.fromarray(c.base)
        labels, direct = parse(net, photo), parse(net, image)
        mixed = parse(net, Image.blend(photo, image, c.source["mix"]))
        _, lock, trusted, _ = layer_masks(image, labels, direct, mixed)
        np.testing.assert_array_equal(c.background, trusted)
        np.testing.assert_array_equal(c.lock, lock)
        safe = trusted & ~lock
        extra = review_paper(image, Direction(**c.source["direction"]), labels, mixed, direct, trusted, lock)
        wide = np.asarray(Image.fromarray((labels == 0).astype(np.uint8)).filter(ImageFilter.MinFilter(17)), bool)
        face = np.isin(labels, (1, *DETAILS))
        if not wide.any() or not face.any() or np.any(extra & (~wide | c.hair | lock | safe)):
            raise ValueError("参照范围或补充区域异常")
        work = Studio.create(out/name, replace(c, paper_candidate=extra if extra.any() else None),
                             min_strokes=0, bank=old.bank)
        stats = {"background_pixels": int(wide.sum()), "extra": int(extra.sum()),
                 "base": emphasis(c.base, face, wide), "reviewed": None}
        for key, mask in (("normal", safe), ("reviewed", safe | extra)):
            token = None
            if key == "reviewed":
                if not extra.any():
                    continue
                token, overlay = app.paper_review(name, 0)
                overlay.save(work.root/"review.png")
            pending = app.preview(name, 0, "背景安静一点，人物不动，眼睛不要动", review_id=token)["candidate"]
            revision = app.confirm(name, pending["id"])["current"]
            result = Studio(work.root).current_image()
            np.testing.assert_array_equal(result[~mask], c.base[~mask])
            stats[key] = {"coverage": float((wide & mask).sum()/wide.sum()), "revision": revision,
                          "checks": pending["checks"], "wide": emphasis(result, face, wide)}
            app.undo(name, revision)
            np.testing.assert_array_equal(work.current_image(), c.base)
        rows[name] = stats
    if not rows:
        raise ValueError("没有有效画稿")
    report = {"source": data["source"], "rows": rows, "filtered": filtered}
    (out/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), "utf-8")
    for name, stats in rows.items():
        print(name, stats["extra"], [None if not stats[k] else (round(stats[k]["coverage"], 3),
              round(stats[k]["wide"]["gap"], 2)) for k in ("normal", "reviewed")])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out", "baseline", "parser"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--public", type=Path)
    run(**vars(cli.parse_args()))
