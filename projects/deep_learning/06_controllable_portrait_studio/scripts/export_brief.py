"""用本机评测输出生成可导入 Notion 的 Markdown 和相对路径配图，不包含原始照片。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image


def export(root: Path, out: Path, subject: str) -> None:
    report = json.loads((root / "report.json").read_text(encoding="utf-8"))
    cases = {r["style"]: r for r in report["rows"] if r["frame"] == subject}
    if not cases or not subject.isascii() or not subject.replace("-", "").isalnum():
        raise ValueError("人物不在报告中")
    styles = ("pencil", "soft", "watercolor", "wash", "comic", "bold")
    if not all("edits" in cases.get(style, {}) for style in styles):
        raise ValueError("展示人物没有六套完整记录，不能补图")

    def frame(style: str, version: str) -> Image.Image:
        folder = root / subject / style
        row = cases[style]
        with Image.open(folder/f"{version}.png") as im:
            image = im.convert("RGB")
        expected = row["rgb_sha256"]
        if version != "base":
            index = json.loads((folder/"project.json").read_text(encoding="utf-8"))
            expected = index["versions"][int(version[1:])]["pixels"]
        if sha256(image.tobytes()).hexdigest() != expected:
            raise ValueError(f"成图不符合记录：{style}/{version}")
        return image

    gallery = Image.new("RGB", (3*392, 2*488), "white")
    for i, style in enumerate(styles):
        gallery.paste(frame(style, "base"), (4+i//2*392, 4+i%2*488))
    details = Image.new("RGB", (4*173, 3*83), "white")
    for y, style in enumerate(("pencil", "wash", "bold")):
        for x, key in enumerate(("base", "v1", "v2", "v3")):
            details.paste(frame(style, key).crop((111, 75, 276, 150)), (4+x*173, 4+y*83))
    source = Path(__file__).resolve().parents[1] / "docs/00-从照片到可继续修改的画.md"
    sections = source.read_text(encoding="utf-8").split("\n## ")
    intro, global_art, local_art, results = sections
    global_art += ("\n![三类画法](images/styles.png)\n\n"
                   "上排是铅笔素描、透明水彩和彩色漫画；下排是相同输入的柔和素描、层次水彩和高对比漫画。\n")
    local_art += ("\n![发丝局部](images/strokes.png)\n\n"
                  "三行分别是素描、水彩和漫画。由左至右：底稿、建立笔层、加二十笔、缩细 35%。\n")
    out.mkdir(parents=True, exist_ok=False)
    (out/"images").mkdir()
    gallery.save(out/"images/styles.png")
    details.save(out/"images/strokes.png")
    (out/"overview.md").write_text("\n## ".join([intro, global_art, local_art, results]), encoding="utf-8")
    with ZipFile(out/"notion.zip", "x", compression=ZIP_DEFLATED) as archive:
        for name in ("overview.md", "images/styles.png", "images/strokes.png"):
            archive.write(out/name, name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--subject", default="m-061-01")
    args = cli.parse_args()
    export(args.run, args.out, args.subject)
