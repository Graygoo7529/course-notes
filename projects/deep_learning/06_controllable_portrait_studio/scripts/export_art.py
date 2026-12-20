"""从验证记录生成独立画法选择页。仅放起稿和成图缩略图，不含原照片或模型。"""

import argparse
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from portrait_studio.art import LOOKS, OPTIONS, STYLES, catalog, label, medium
from portrait_studio.commands import compile_request

if __package__:
    from .evaluate_art import CONTROLS
else:
    from evaluate_art import CONTROLS


def thumbnail(path: Path, digest: str, width: int) -> str:
    with Image.open(path) as im:
        if im.mode != "RGB" or im.size != (384, 480) or sha256(im.tobytes()).hexdigest() != digest:
            raise ValueError("画稿与记录不符")
        small = im.resize((width, width*5//4), Image.Resampling.LANCZOS)
        buf = BytesIO()
        small.save(buf, "WEBP", quality=76)
    return "data:image/webp;base64,"+b64encode(buf.getvalue()).decode("ascii")


def export(root: Path, out: Path, count: int) -> None:
    record = json.loads((root/"report.json").read_text(encoding="utf-8"))
    if record["source"] != "val" or not 1 <= count <= 19:
        raise ValueError("仅支持验证集前 1～19 人")
    menu = catalog()
    cases = {f"look-{i}": name for i, name in enumerate(LOOKS)} | CONTROLS
    people = list(dict.fromkeys(r["frame"] for r in record["rows"]))[:count]
    if len(people) != count:
        raise ValueError("实验尚未完成")
    images = {name: {} for name in people}
    for row in record["rows"]:
        subject, key = row["frame"], row["key"]
        if subject not in images:
            continue
        if key not in cases or row["text"] != cases[key] or key in images[subject]:
            raise ValueError("画法或实验编号不符")
        folder = (root/subject/key).resolve()
        if not folder.is_relative_to(root.resolve()) or len(folder.relative_to(root.resolve()).parts) != 2:
            raise ValueError("画稿路径越界")
        images[subject][key] = None if row["filtered"] else {
            "initial": thumbnail(folder/"initial.png", row["initial"], 176),
            "final": thumbnail(folder/"base.png", row["final"], 240),
            "pen": row["can_draw"],
        }
    for index, group in enumerate(images.values()):
        if set(group) != (set(cases) if index < 6 else set(cases)-set(CONTROLS)):
            raise ValueError("缺失实验记录，不能当作过滤")
    designs = {}
    for key, text in cases.items():
        request = compile_request(text, 0)
        assert request.direction and request.style
        designs[key] = {"base": next(t for t in menu["base"] if STYLES[t] == request.style),
                        "kind": medium(request.style), "settings": {
                            k: label(k, v) for k, v in request.direction.settings().items()}}
    options = {k: [label(k, v) for v in dict.fromkeys(opt.values())] for k, opt in OPTIONS.items()}
    counts = record["summary"]["looks"]
    data = json.dumps({"images": images, "menu": menu, "designs": designs, "options": options, "counts": counts},
                      ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    page = Path(__file__).with_name("art.html").read_text(encoding="utf-8")
    with out.open("x", encoding="utf-8") as stream:
        stream.write(page.replace("__ART_DATA__", data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--count", type=int, default=19)
    args = cli.parse_args()
    export(args.root, args.out, args.count)
