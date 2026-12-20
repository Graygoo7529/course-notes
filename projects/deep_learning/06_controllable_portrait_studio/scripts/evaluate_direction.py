"""固定画种、人物和噪声，交叉改变中文配色和铺色范围。公开样例与 CUHK 验证集分开。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageFilter

from portrait_studio.commands import compile_request


def measures(image: Image.Image, background: np.ndarray) -> dict:
    pixels = np.asarray(image, dtype=float)[background]
    if not len(pixels):
        raise ValueError("没有可供比较的背景")
    return {"warmth": float((pixels[:, 0]-pixels[:, 2]).mean()),
            "white": float((pixels.min(axis=1) >= 235).mean()*100)}


def paired(rows: list[dict], axis: str) -> dict:
    """先在同人、另一条件相同的有效对上作差，再对人物等权平均。"""
    other, first, second, metric = {
        "palette": ("paper", "warm", "cool", "warmth"),
        "paper": ("palette", "open", "full", "white"),
    }[axis]
    groups = {}
    for row in rows:
        if not row["filtered"]:
            key = (row["frame"], row[other])
            groups.setdefault(key, {})[row[axis]] = row
    people: dict[str, list] = {}
    for (frame, _), pair in groups.items():
        if first in pair and second in pair:
            people.setdefault(frame, []).append([
                pair[first][stage][metric]-pair[second][stage][metric] for stage in ("initial", "final")
            ])
    delta = {frame: np.mean(pairs, axis=0).tolist() for frame, pairs in people.items()}
    return {"pairs": sum(map(len, people.values())), "people": len(people),
            "positive": sum(d[1] > 0 for d in delta.values()),
            "initial_final": np.mean(list(delta.values()), axis=0).tolist() if delta else None,
            "by_frame": delta}


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for style in ("wash", "comic"):
        sample = [r for r in rows if r["style"] == style]
        valid = [r for r in sample if not r["filtered"]]
        summary[style] = {"attempts": len(sample), "valid": len(valid),
                          "with_pen": sum(r["capacity"] >= 20 for r in valid),
                          "palette": paired(sample, "palette"), "paper": paired(sample, "paper")}
    return summary


def inputs(baseline: Path, public: Path | None) -> list:
    from portrait_studio.capture import capture
    from portrait_studio.validation import validation_pairs

    if public is None:
        return [(p.subject, p) for p in validation_pairs(baseline)]
    frames = []
    for item in json.loads((public/"samples.json").read_text(encoding="utf-8")):
        key = item["id"]
        if not key.isidentifier():
            raise ValueError("样例编号不符")
        path = public/"data/public"/f"{key}.jpg"
        if sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("公开样例与许可清单不符")
        frames.append((key, capture(path)))
    return frames


def run(out: Path, baseline: Path, parser: Path, public: Path | None) -> None:
    from portrait_studio.paint import Painter

    out.mkdir(parents=True, exist_ok=False)
    frames = inputs(baseline, public)
    painter = Painter(baseline, parser)
    rows: list[dict] = []
    for frame, source in frames:
        prepared = painter.prepare(source)
        mask = Image.fromarray((prepared.labels == 0).astype("uint8")).filter(ImageFilter.MinFilter(17))
        bg = np.asarray(mask, dtype=bool)
        for style in ("层次水彩", "彩色漫画"):
            for palette in ("暖色调", "冷色调"):
                for paper in ("多留白", "铺满底色"):
                    text = f"{style}，{palette}，{paper}"
                    request = compile_request(text, 0)
                    d = request.direction
                    assert d and request.style
                    folder = out/frame/f"{request.style}-{d.palette}-{d.paper}"
                    start = perf_counter()
                    result = painter.paint(prepared, request, folder)
                    row: dict = {"frame": frame, "style": request.style, "text": text,
                           "palette": d.palette, "paper": d.paper, "filtered": result["filtered"],
                           "seconds": perf_counter()-start, "background": int(bg.sum())}
                    if not result["filtered"]:
                        _, initial = prepared.compose(request)
                        initial.save(folder/"initial.png")
                        with Image.open(folder/"base.png") as final:
                            row.update(initial=measures(initial, bg), final=measures(final, bg),
                                       capacity=result["capacity"], rgb_sha256=sha256(final.tobytes()).hexdigest())
                    rows.append(row)
        report = {"source": "public" if public else "val", "rows": rows, "summary": summarize(rows)}
        temp = out/"report.tmp"
        temp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(out/"report.json")
        print(frame, len(rows), "attempts", sum(r["filtered"] for r in rows), "filtered", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--parser", type=Path, required=True)
    cli.add_argument("--public", type=Path, help="改用 04 目录中经清单核对的公开照片，不混入验证集")
    args = cli.parse_args()
    run(args.out, args.baseline, args.parser, args.public)
