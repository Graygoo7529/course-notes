"""同一原帧的两份已选设计：换色重画和保护已有画稿分开检查。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from portrait_studio.commands import compile_request
from portrait_studio.feedback import colors, feedback
from portrait_studio.intent import fields
from portrait_studio.studio import Studio

if __package__:
    from .evaluate_direction import inputs
else:
    from evaluate_direction import inputs


def check_pair(first: str, second: str) -> None:
    a, b = [fields(compile_request(t, 0)) for t in (first, second)]
    expected = {"style": "wash", "chroma": "muted", "focus": "portrait", "palette": "藤紫配杏黄"}
    if not expected.items() <= a.items() or b != a | {"palette": "松绿配薄荷"}:
        raise ValueError("本对照只允许从藤紫配杏黄改为松绿配薄荷，其他设计项完全一致")


def summarize(rows: list[dict]) -> dict:
    pairs = [r for r in rows if "delta" in r]
    result = {"attempts": 2*len(rows), "pairs": len(pairs),
              "valid": {k: sum(not r[k]["filtered"] for r in rows) for k in ("before", "after")}}
    for key in ("purple_pct", "green_pct", "lock_mae"):
        values = [r["delta"][key] for r in pairs]
        result[key] = {"mean": float(np.mean(values)) if values else None,
                       "positive": sum(v > 0 for v in values), "negative": sum(v < 0 for v in values)}
    return result


def run(out: Path, baseline: Path, parser: Path, public: Path | None, first: str, second: str) -> None:
    from portrait_studio.paint import Painter

    check_pair(first, second)
    out.mkdir(parents=True, exist_ok=False)
    frames = inputs(baseline, public)
    painter = Painter(baseline, parser)
    rows = []
    for name, source in frames:
        prepared = painter.prepare(source)
        bg = Image.fromarray((prepared.labels == 0).astype("uint8")).filter(ImageFilter.MinFilter(17))
        mask = np.asarray(bg, dtype=bool)
        row: dict = {"frame": name}
        valid = {}
        for key, text in (("before", first), ("after", second)):
            folder = out/name/key
            request = compile_request(text, 0)
            result = painter.paint(prepared, request, folder)
            row[key] = {"filtered": result["filtered"]}
            if result["filtered"]:
                continue
            studio = Studio(folder)
            valid[key] = studio.canvas
            _, initial = prepared.compose(request)
            initial.save(folder/"initial.png")
            base = studio.current_image()
            row[key].update(initial=colors(np.asarray(initial), mask), final=colors(base, mask),
                            sha256=sha256(base.tobytes()).hexdigest(), feedback=feedback(studio, 0))
            if studio.status()["pending"] is not None:
                raise ValueError("试画不应写入候选")
        if len(valid) == 2 and mask.any():
            a, b = valid["before"], valid["after"]
            for k in ("frame_id", "seed", "prompt", "negative", "strength", "steps", "weight",
                      "guidance", "adapter_sha256", "generator_sha256"):
                if a.source[k] != b.source[k]:
                    raise ValueError(f"对照条件不一致：{k}")
            row["delta"] = {k: row["after"]["final"][k]-row["before"]["final"][k]
                            for k in ("purple_pct", "green_pct")}
            if not a.lock.any():
                raise ValueError("缺少五官参照区")
            row["delta"]["lock_mae"] = float(np.abs(a.base[a.lock].astype(float)-b.base[a.lock]).mean())
        rows.append(row)
        report = {"source": "public" if public else "val", "commands": [first, second],
                  "rows": rows, "summary": summarize(rows)}
        tmp = out/"report.tmp"
        tmp.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        tmp.replace(out/"report.json")
    print(summarize(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--parser", type=Path, required=True)
    cli.add_argument("--public", type=Path)
    cli.add_argument("--first", required=True)
    cli.add_argument("--second", required=True)
    run(**vars(cli.parse_args()))
