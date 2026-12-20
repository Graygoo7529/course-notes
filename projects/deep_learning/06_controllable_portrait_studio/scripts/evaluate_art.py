"""八套画法与单项控制实验，人物等权；不补抽，不将无图当成零差异。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from portrait_studio.art import LOOKS
from portrait_studio.commands import compile_request
from portrait_studio.planning import Refusal
from portrait_studio.studio import Studio

if __package__:
    from .evaluate_direction import inputs
else:
    from evaluate_direction import inputs


# 每组共享基准，其他条件只覆盖一个字段。编号不依赖输入文本。
CONTROLS = {
    "ink": "铅笔素描，明暗柔和，简化细节，交叉排线",
    "contrast": "铅笔素描，明暗分明，简化细节，交叉排线",
    "detail": "铅笔素描，明暗柔和，强化细节，交叉排线",
    "grain": "铅笔素描，明暗柔和，简化细节，炭粉颗粒",
    "poster": "彩色漫画，靛蓝配杏黄，铺满底色，浓彩，网点底",
    "chroma": "彩色漫画，靛蓝配杏黄，铺满底色，淡彩，网点底",
    "focus": "彩色漫画，靛蓝配杏黄，铺满底色，浓彩，网点底，突出人物",
    "rays": "彩色漫画，靛蓝配杏黄，铺满底色，浓彩，放射底",
    "wet": "层次水彩，松绿配薄荷，铺满底色，湿画晕染",
    "dry": "层次水彩，松绿配薄荷，铺满底色，水彩飞白",
}
PAIRS = {
    "contrast": ("contrast", "ink"), "detail": ("detail", "ink"),
    "chroma": ("poster", "chroma"), "focus": ("poster", "focus"),
    "grain": ("grain", "ink"), "rays": ("rays", "poster"), "dry": ("dry", "wet"),
}


def measurements(image: Image.Image, fg: np.ndarray, bg: np.ndarray) -> dict:
    gray = image.convert("L")
    tone = np.asarray(gray, dtype=float)
    edges = np.abs(tone - np.asarray(gray.filter(ImageFilter.GaussianBlur(2))))
    return {"contrast": float(tone[fg].std()), "detail": float(edges[fg].mean()),
            "chroma": float(np.ptp(np.asarray(image)[bg], axis=1).mean()),
            "focus": float(255-tone[bg].mean())}


def compare(samples: dict, fg: np.ndarray, bg: np.ndarray) -> dict:
    """纹理不作审美排名：观察起稿差分在最终画面中还剩多少空间对应关系。"""
    changes = {}
    for key, (a, b) in PAIRS.items():
        if a not in samples or b not in samples:
            continue
        if key in ("grain", "rays", "dry"):
            region = fg if key == "grain" else bg
            deltas = [np.asarray(x.convert("L"), float)[region]-np.asarray(y.convert("L"), float)[region]
                      for x, y in zip(samples[a], samples[b], strict=True)]
            if min(d.std() for d in deltas) > 0:
                changes[key] = float(np.corrcoef(*deltas)[0, 1])
        else:
            changes[key] = [measurements(x, fg, bg)[key]-measurements(y, fg, bg)[key]
                            for x, y in zip(samples[a], samples[b], strict=True)]
    return changes


def summarize(rows: list[dict], deltas: dict) -> dict:
    counts, effects = {}, {}
    for name in LOOKS:
        group = [r for r in rows if r["text"] == name]
        counts[name] = {"attempts": len(group), "valid": sum(not r["filtered"] for r in group),
                        "can_draw": sum(r.get("can_draw", False) for r in group)}
    for key in PAIRS:
        values = [row[key] for row in deltas.values() if key in row]
        effects[key] = {"n": len(values), "mean": np.mean(values, axis=0).tolist() if values else None,
                        "positive": sum((v[-1] if isinstance(v, list) else v) > 0 for v in values)}
    return {"looks": counts, "effects": effects}


def run(out: Path, baseline: Path, parser: Path, public: Path | None) -> None:
    from portrait_studio.paint import Painter

    out.mkdir(parents=True, exist_ok=False)
    frames = inputs(baseline, public)
    painter = Painter(baseline, parser)
    rows, deltas = [], {}
    for index, (name, source) in enumerate(frames):
        prepared = painter.prepare(source)
        cases = {f"look-{i}": title for i, title in enumerate(LOOKS)}
        if index < 6:
            cases.update(CONTROLS)
        samples = {}
        for key, text in cases.items():
            request = compile_request(text, 0)
            folder = out/name/key
            result = painter.paint(prepared, request, folder)
            row: dict = {"frame": name, "key": key, "text": text, "filtered": result["filtered"]}
            rows.append(row)
            if result["filtered"]:
                continue
            _, initial = prepared.compose(request)
            initial.save(folder/"initial.png")
            studio = Studio(folder)
            final = Image.fromarray(studio.canvas.base)
            try:
                studio.inspect_request(compile_request("头发画20笔，眼睛不要动", 0))
            except Refusal as exc:
                row.update(can_draw=False, reason=str(exc))
            else:
                row.update(can_draw=True)
            row.update(initial=sha256(initial.tobytes()).hexdigest(), final=sha256(final.tobytes()).hexdigest())
            if key in CONTROLS:
                samples[key] = (initial, final)
        if index < 6:
            labels = Image.fromarray((prepared.labels != 0).astype(np.uint8))
            fg = np.asarray(labels.filter(ImageFilter.MinFilter(17)), bool)
            bg = ~np.asarray(labels.filter(ImageFilter.MaxFilter(17)), bool)
            if not (fg.any() and bg.any()):
                raise ValueError("缺少人物或背景参照区")
            deltas[name] = compare(samples, fg, bg)
        report = {"source": "public" if public else "val", "rows": rows, "changes": deltas,
                  "summary": summarize(rows, deltas)}
        tmp = out/"report.tmp"
        tmp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        tmp.replace(out/"report.json")
        print(name, len(rows), "attempts", sum(r["filtered"] for r in rows), "filtered", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--parser", type=Path, required=True)
    cli.add_argument("--public", type=Path, help="仅用 04 的公开照片，结果与 CUHK 验证集分开")
    args = cli.parse_args()
    run(args.out, args.baseline, args.parser, args.public)
