"""只读回查第 16 章：哪些独立锁区只来自素描解析，并挡住了计划中的暗色侧发？"""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from portrait_studio.hairstyle import _locks, parse_hair, propose, resolve_hair
from portrait_studio.studio import Studio
if __package__:
    from .evaluate_sidehair import GUIDES, SEEDS, STUDY
else:
    from evaluate_sidehair import GUIDES, SEEDS, STUDY


def islands(lock: np.ndarray, corroborated: np.ndarray, conflict: np.ndarray):
    """只报告与其他两路保护完全不相交的连通块。疑点不是解锁许可。"""
    import cv2

    n, components, boxes, _ = cv2.connectedComponentsWithStats(lock.astype("uint8"))
    for i in range(1, n):
        part = components == i
        if (part & corroborated).any() or not (part & conflict).any():
            continue
        yield boxes[i].tolist(), part


def trace(works: Path, dev: Path, other: Path, baseline: Path, parser: Path) -> None:
    from portrait_studio.parsing import DETAILS, PARSER_SHA, load_parser, parse, regions
    from portrait_studio.validation import portrait, validation_pairs

    pairs = validation_pairs(baseline)
    net = load_parser(parser, "cuda")
    examined, findings = 0, {}
    for group, folder in (("previous", dev), ("other", other)):
        run = json.loads((folder/"run.json").read_bytes())
        if (run["group"] != group or run["parser"] != PARSER_SHA or run["drafts"]
                or run["requests"]["wave"]["text"] != STUDY["wave"]):
            raise ValueError("需要第 16 章完整七路推理记录")
        sample = [p for p in pairs if (p.subject in GUIDES) == (group == "previous")]
        for pair, row in zip(sample, run["rows"], strict=True):
            f = pair.subject
            if row["frame"] != f:
                raise ValueError("验证人物顺序不符")
            if "rejected" in row:
                continue
            c = Studio(works/f/"pencil").canvas
            if (c.source["split"] != "val" or c.source["photo_sha256"] != pair.photo_sha256
                    or sha256(c.base.tobytes()).hexdigest() != row["base_sha256"]):
                raise ValueError("底稿或照片不匹配")
            photo, draft = portrait(pair.photo), Image.fromarray(c.base)
            labels = parse(net, photo)
            direct = parse(net, draft)
            mixed = parse(net, Image.blend(photo, draft, c.source["mix"]))
            _, corroborated, _ = regions(labels, mixed)
            _, direct_lock, _ = regions(labels, direct)
            np.testing.assert_array_equal(c.lock, direct_lock | corroborated)
            p = propose(c, labels)
            geometry = resolve_hair(parse_hair(STUDY["wave"]), p.anchors, labels)
            if asdict(geometry) != row["geometry"]["wave"]:
                raise ValueError("几何参数不匹配")
            raw, _ = _locks(c.base, p.anchors, geometry)
            with Image.open(folder/f/"wave.png") as im:
                np.testing.assert_array_equal(np.asarray(im), p.wave)
            bright = np.asarray(draft.convert("L")) > 160
            dark = np.asarray(Image.fromarray(raw).convert("L")) < 105
            side = (p.anchors.side_distance(labels.shape[1]) >= 0) & np.isin(labels, (0, 8, 9, 13))
            conflict = bright & dark & side
            examined += 1
            hits = []
            for box, part in islands(c.lock, corroborated, conflict):
                sources = direct[part & np.isin(direct, DETAILS)]
                hits.append({"x_y_w_h_area": box, "labels": np.unique(sources).tolist(),
                             "sources": int(sources.size), "blocked": int((part & conflict).sum())})
            if not hits:
                continue
            if [t["seed"] for t in row["trials"]] != list(SEEDS):
                raise ValueError("种子不完整")
            checked = 0
            for trial in row["trials"]:
                for name in STUDY:
                    item = trial["methods"][name]
                    if item["filtered"]:
                        continue
                    with Image.open(folder/f/f"{name}-{trial['seed']}.png") as im:
                        rgb = np.array(im)
                    if sha256(rgb.tobytes()).hexdigest() != item["sha256"]:
                        raise ValueError("成图与记录不符")
                    np.testing.assert_array_equal(rgb[c.lock], c.base[c.lock])
                    checked += 1
            findings[f] = {"islands": hits, "checked": checked}
    print(json.dumps({"examined": examined, "findings": findings}, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("works", "dev", "other"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--parser", type=Path, required=True)
    trace(**vars(cli.parse_args()))
