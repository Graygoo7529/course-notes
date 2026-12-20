"""核对 S4 事例并导出离线答辩材料。只嵌入验证画稿，不含原照片、权重和路径。"""

import argparse
from base64 import b64encode
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from portrait_studio.commands import compile_request
from portrait_studio.feedback import feedback
from portrait_studio.intent import fields, propose
from portrait_studio.studio import Studio

if __package__:
    from .evaluate_intent import AUTUMN, CHANGE
    from .evaluate_revision import check_pair, summarize
else:
    from evaluate_intent import AUTUMN, CHANGE
    from evaluate_revision import check_pair, summarize


PERSON = "f1-014-01"


def preview(image: Image.Image) -> str:
    small = image.copy()
    small.thumbnail((288, 360), Image.Resampling.LANCZOS)
    buffer = BytesIO()
    small.save(buffer, "WEBP", quality=81)
    return "data:image/webp;base64,"+b64encode(buffer.getvalue()).decode()


def figures(course: Path, custom: Path, out: Path, font: str) -> list[list[str]]:
    """固定同一位人物。素描取主种子，彩稿只取 V0，不把后续加笔算入设计对照。"""
    with (course/"scored/cases.csv").open(encoding="utf-8-sig") as stream:
        rows = {r["route"]: r for r in csv.DictReader(stream) if r["id"] == PERSON and r["seed"] in ("", "42")}
    ink = []
    for key in ("artist", "gan", "fusion", "fusion_equal"):
        with Image.open(course/"validation"/PERSON/f"{key}.png") as image:
            if key != "artist" and sha256(image.tobytes()).hexdigest() != rows[key]["sha256"]:
                raise ValueError("素描与计分记录不符")
            ink.append(image.convert("RGB"))
    groups = [("01   素描 · 同一份结构初稿", ["画师参考", "cGAN", "融合 0.35", "融合 0.60"], ink)]
    for index, (title, name, words) in enumerate([
        ("02   水彩 · 逐项修改设计", "暮色水彩", ["靛蓝配杏黄", "淡彩", "突出人物"]),
        ("03   漫画 · 逐项修改设计", "霓虹漫画", ["松绿配珊瑚", "网点底", "多留白"]),
    ]):
        paintings = []
        for step in range(4):
            studio = Studio(custom/f"trial-{index}-{step}")
            source = studio.canvas.source
            expected = fields(compile_request("，".join([name, *words[:step]]), 0))
            if (source["split"] != "val" or source["frame_id"] != PERSON or source["seed"] != 42
                    or {"style": source["style"], **source["direction"]} != expected):
                raise ValueError("彩稿与画法、人物或种子不符")
            paintings.append(Image.fromarray(studio.canvas.base))
        groups.append((title, [name, *("+ "+word for word in words)], paintings))
    board = Image.new("RGB", (1616, 1830), "#f9f7f1")
    pen = ImageDraw.Draw(board)
    for i, (title, captions, images) in enumerate(groups):
        y = i*610
        pen.text((23, y+10), title, font=ImageFont.truetype(font, 32), fill="#174d49")
        for j, (caption, image) in enumerate(zip(captions, images, strict=True)):
            x = 22+396*j
            pen.text((x, y+61), caption, font=ImageFont.truetype(font, 24), fill="#24313b")
            board.paste(image.resize((384, 480), Image.Resampling.LANCZOS), (x, y+102))
    board.save(out/"report.png")
    return [[preview(im) for im in images] for _, _, images in groups]


def export(plans: Path, works: Path, course: Path, custom: Path, out: Path, font: str) -> None:
    language = json.loads(plans.read_bytes())
    report = json.loads((works/"report.json").read_bytes())
    demo = next(r for r in language["rows"] if r["group"] == "demo")
    first = propose(AUTUMN, opinions=demo["votes"])
    second = propose(CHANGE, previous=first["command"])
    if (demo["text"] != AUTUMN or first != demo["result"] or second != language["revision"]
            or [first["command"], second["command"]] != report["commands"]):
        raise ValueError("设计与成图实验不是同一份计划")
    check_pair(*report["commands"])
    if (report["source"] != "val" or len(report["rows"]) != 19
            or summarize(report["rows"]) != report["summary"]):
        raise ValueError("需要完整的验证记录")
    people = {}
    for row in report["rows"]:
        name = row["frame"]
        if not name.replace("-", "").isalnum() or name in people:
            raise ValueError("人物编号无效")
        entry = {"delta": row.get("delta")}
        for key in ("before", "after"):
            if row[key]["filtered"]:
                continue
            directory = (works/name/key).resolve()
            if not directory.is_relative_to(works.resolve()):
                raise ValueError("画稿路径越界")
            studio = Studio(directory)
            source = studio.canvas.source
            expected = fields(compile_request(first["command"] if key == "before" else second["command"], 0))
            if (source["frame_id"] != name or source["split"] != "val" or studio.status()["current"] != 0
                    or {"style": source["style"], **source["direction"]} != expected
                    or sha256(studio.canvas.base.tobytes()).hexdigest() != row[key]["sha256"]):
                raise ValueError("作品不符合验证记录")
            entry[key] = preview(Image.fromarray(studio.canvas.base))
            if key == "after":
                assessment = feedback(studio, 0)
                entry["whole"] = assessment["whole"]["purple_pixels"]
                entry["background"] = assessment["background"]
                entry["options"] = []
                for opt in assessment["suggestions"]:
                    if "薄荷绿" not in opt["text"]:
                        continue
                    trial, pixels = studio.trial(compile_request(opt["text"], 0))
                    if trial["checks"] != opt["checks"]:
                        raise ValueError("只读候选不一致")
                    entry["options"].append({**opt, "image": preview(Image.fromarray(pixels))})
        people[name] = entry
    out.mkdir(parents=True, exist_ok=False)
    pictures = figures(course, custom, out, font)
    data = {"people": people, "summary": report["summary"], "input": AUTUMN, "change": CHANGE,
            "commands": report["commands"], "pictures": pictures}
    template = Path(__file__).with_name("intent.html").read_text(encoding="utf-8")
    body = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (out/"index.html").write_text(template.replace("__STUDY__", body), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("plans", "works", "course", "custom", "out"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--font", default="msyh.ttc")
    export(**vars(cli.parse_args()))
