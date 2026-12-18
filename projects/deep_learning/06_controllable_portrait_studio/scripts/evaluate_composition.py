"""六种中文起稿请求的配对验证。每次生成只调用一次扩散，后续局部操作共用画稿。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from portrait_studio.commands import compile_request
from portrait_studio.paint import Painter
from portrait_studio.parsing import parse
from portrait_studio.studio import Studio
from portrait_studio.validation import portrait, validation_pairs


CASES = {
    "pencil": "请帮我画一张铅笔素描",
    "soft": "来一张柔和素描",
    "watercolor": "画成透明水彩",
    "wash": "画一张层次水彩",
    "comic": "给我画一幅彩色漫画",
    "bold": "画成高对比漫画",
}
LOCAL = {
    "pencil": "头发画一百六十笔，背景留白，保护眉眼",
    "watercolor": "背景偏暖一点，头发画八十笔，再轻一点，眼睛不要动",
    "comic": "背景加网点，头发画六十笔，再细一点，别动眼睛",
}


def inspect_style(base: np.ndarray, skin: np.ndarray) -> dict:
    """用同一照片的皮肤区域对照高光、暗部和局部反差，不评价身份。"""
    gray = np.asarray(Image.fromarray(base).convert("L"), dtype=float)
    pixels = gray[skin]
    if not len(pixels):
        raise ValueError("缺少皮肤标签")
    return {
        "skin_high": float((pixels >= 245).mean()), "skin_mean": float(pixels.mean()),
        "contrast": float(gray.std()), "skin_gradient": float(np.abs(np.diff(gray, axis=0))[skin[:-1]].mean()),
    }


def edit(studio: Studio, text: str) -> dict:
    canvas = studio.canvas
    assert canvas.background is not None
    fixed = canvas.lock | ~(canvas.hair | canvas.background)
    candidate = studio.preview_text(text, 0)
    studio.confirm(candidate["id"])
    first = studio.current_image()
    np.testing.assert_array_equal(first[fixed], canvas.base[fixed])
    change = np.any(first != canvas.base, axis=2)
    hair = int((change & canvas.hair).sum())
    bg = int((change & canvas.background).sum())
    if not hair or not bg:
        raise ValueError("组合修改必须在两个区域都产生变化")
    second = studio.preview_text("头发再加二十笔，别变粗，背景不变", 1)
    studio.confirm(second["id"])
    dense = studio.current_image()
    np.testing.assert_array_equal(dense[~canvas.hair], first[~canvas.hair])
    third = studio.preview_text("把这些发丝画细百分之三十五，位置和间距别变，恢复原背景", 2)
    studio.confirm(third["id"])
    reopened = Studio(studio.root)
    final = reopened.current_image()
    np.testing.assert_array_equal(final[~canvas.hair | canvas.lock], canvas.base[~canvas.hair | canvas.lock])
    if reopened.undo() != 2:
        raise AssertionError("撤销未回到父版本")
    np.testing.assert_array_equal(reopened.current_image(), dense)
    reopened.checkout(3)
    return {"hair": hair, "background": bg, "checks": [c["checks"] for c in (candidate, second, third)]}


def run(root: Path, parser: Path, out: Path, count: int) -> None:
    pairs = validation_pairs(root)
    if not 1 <= count <= len(pairs):
        raise ValueError("只接受验证集前 1～19 人")
    out.mkdir(parents=True, exist_ok=False)
    painter = Painter(root, parser)
    rows = []
    for pair in pairs[:count]:
        skin = parse(painter.parser, portrait(pair.photo)) == 1
        for style, text in CASES.items():
            folder = out / pair.subject / style
            result = painter.paint(pair, compile_request(text, 0), folder)
            rows.append(result)
            if result["filtered"]:
                continue
            studio = Studio(folder)
            canvas = studio.canvas
            result["rgb_sha256"] = sha256(canvas.base.tobytes()).hexdigest()
            result.update(inspect_style(canvas.base, skin))
            try:
                result["edits"] = edit(studio, LOCAL[canvas.source["medium"]])
            except ValueError as exc:
                result["rejected"] = str(exc)
        print(pair.subject, [(r["style"], "filtered" if r["filtered"] else r.get("rejected", "ok"))
                             for r in rows[-len(CASES):]], flush=True)
        record = {"count": count, "requests": CASES, "local": LOCAL, "rows": rows}
        temp = out / "report.tmp"
        temp.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temp.replace(out / "report.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--baseline", type=Path, required=True)
    cli.add_argument("--parser", type=Path, required=True)
    cli.add_argument("--count", type=int, default=19)
    args = cli.parse_args()
    run(args.baseline, args.parser, args.out, args.count)
