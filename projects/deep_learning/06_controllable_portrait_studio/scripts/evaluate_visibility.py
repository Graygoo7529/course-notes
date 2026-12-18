"""在 evaluate_composition 的 V1 上只读比较加笔范围。像素差不是发量或人眼辨识率。"""

import argparse
from bisect import bisect_left
import csv
from functools import cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from portrait_studio.drawing import backdrop, render
from portrait_studio.planning import Layer, Plan, apply
from portrait_studio.studio import Studio


SIZE = (192, 240)
TARGET = 25
STEP = 10
LIMIT = 200


def thumb(image: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(image).resize(SIZE, Image.Resampling.BOX), dtype=float)


def measure(studio: Studio) -> dict:
    """只在相同笔库前缀上增加同向深线或高光，保留 V1 的宽度、浓淡和背景。"""
    versions = json.loads(studio.index.read_text(encoding="utf-8"))["versions"]
    layer = Layer(**versions[1]["layer"])
    c = studio.canvas
    if c.background is None or c.source["split"] != "val":
        raise ValueError("需要具有背景层的验证工程")
    base = backdrop(c.base, c.background & ~c.lock, layer.background)
    writable = c.hair & ~c.lock
    mask = thumb(writable.astype(np.uint8)*255) >= 128
    if not mask.any():
        raise ValueError("缩略图没有可评发区")

    def draw(state: Layer) -> np.ndarray:
        return render(base, state.active(studio.bank), writable=writable,
                      require_visible=True, highlight=studio.highlight)

    before = draw(layer)
    if sha256(before.tobytes()).hexdigest() != versions[1]["pixels"]:
        raise ValueError("重渲染与 V1 不符")
    previous = thumb(before)
    remaining = len(studio.bank) - layer.count

    @cache
    def trial(n: int) -> dict:
        after = draw(apply(Plan(1, "add", n), layer, len(studio.bank)))
        if n == 20 and sha256(after.tobytes()).hexdigest() != versions[2]["pixels"]:
            raise ValueError("加 20 笔与 V2 不符")
        if not np.array_equal(before[~writable], after[~writable]):
            raise ValueError("原尺寸选区外或保护区发生变化")
        delta = np.abs(thumb(after)-previous).mean(axis=2)
        return {"n": n, "im10": float(100*(delta >= 10).mean()),
                "signed": float((after[writable].astype(float)-before[writable]).mean()),
                **{f"hair{t}": float(100*(delta[mask] >= t).mean()) for t in (5, 10, 20)}}

    # 当前渲染器对同一幅图只会逐通道增亮或只会压暗；BOX 权重非负，故达标判断单调。
    cap = min(remaining, LIMIT)
    grid = [*range(STEP, cap, STEP), cap]
    index = bisect_left(grid, TARGET, key=lambda n: trial(n)["hair10"])
    hit = index < len(grid)
    row = {"medium": c.source["medium"], "remaining": remaining, "target_hit": hit,
           "writable_area": int(writable.sum()), "v1_hash": versions[1]["pixels"]}
    for name, n in (("fixed20", 20), ("fixed100", 100), ("adaptive", grid[index] if hit else cap)):
        if n <= remaining:
            row.update({name+"_"+key: value for key, value in trial(n).items()})
        else:
            row[name+"_reason"] = "capacity"
    return row


def summarize(rows: list[dict]) -> dict:
    valid = [r for r in rows if "target_hit" in r]
    paired = [r for r in valid if "fixed100_n" in r]
    result: dict = {"requested": len(rows), "available": len(valid), "paired": len(paired),
                    "hits": sum(r["target_hit"] for r in valid),
                    "below_one_percent": sum(r["fixed20_im10"] < 1 for r in valid)}
    for medium in ("all", "pencil", "watercolor", "comic"):
        group = [r for r in paired if medium == "all" or r["medium"] == medium]
        if not group:
            continue
        subjects = {r["frame"] for r in group}
        result[medium] = {}
        for method in ("fixed20", "fixed100", "adaptive"):
            key = method+"_hair10"
            per_person = [np.mean([r[key] for r in group if r["frame"] == f]) for f in subjects]
            result[medium][method] = {
                "count": len(group), "hits": sum(r[key] >= TARGET for r in group),
                "subject_median": float(np.median(per_person)),
                **{field: np.percentile([r[method+"_"+field] for r in group], [10, 50, 90]).tolist()
                   for field in ("n", "im10", "hair5", "hair10", "hair20", "signed")},
            }
    return result


def run(root: Path, out: Path) -> None:
    report = (root/"report.json").read_bytes()
    out.mkdir(parents=True, exist_ok=False)
    rows: list[dict] = []
    for source in json.loads(report)["rows"]:
        row = {k: source[k] for k in ("frame", "style", "filtered")}
        if "edits" in source:
            folder = (root / row["frame"] / row["style"]).resolve()
            if not folder.is_relative_to(root.resolve()):
                raise ValueError("工程目录越界")
            rows.append({**row, **measure(Studio(folder))})
        else:
            rows.append({**row, "skipped": source.get("rejected", "filtered")})
    with (out/"cases.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    config = {"source_sha256": sha256(report).hexdigest(), "size": SIZE, "target_pct": TARGET,
              "step": STEP, "max_added": LIMIT, "percentiles": [10, 50, 90]}
    summary = summarize(rows)
    for name, data in (("run", config), ("summary", summary)):
        (out/f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    print(summary.get("all", "无共同有效样本"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="含 report.json 与 V1、V2 的六画法验证目录")
    cli.add_argument("out", type=Path, help="新的结果目录")
    args = cli.parse_args()
    run(args.root, args.out)
