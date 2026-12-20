"""只从验证画稿和固定短句导出答辩页；候选展示顺序在浏览器内打乱。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from portrait_studio.commands import compile_request
from portrait_studio.intent import fields
from portrait_studio.studio import Studio
if __package__:
    from .export_intent import preview
    from .paint_advisers import EXAMPLES
else:
    from export_intent import preview
    from paint_advisers import EXAMPLES


def export(art: Path, portraits: Path, focus: Path, out: Path) -> None:
    record = json.loads((art/"report.json").read_bytes())
    comparison = json.loads((focus/"report.json").read_bytes())
    if comparison["source"] != "val":
        raise ValueError("仅导出验证稿")
    images, drafts, ideas, edits = {}, {}, {}, {}
    for row in record["rows"]:
        name, key, text, provider = (row[k] for k in ("frame", "trial", "text", "provider"))
        if (not re.fullmatch(r"work-\d{3}", key) or not re.fullmatch(r"[\w-]+", name)
                or text not in EXAMPLES or provider not in ("local", "openai", "gemini")):
            raise ValueError("画稿编号或提案未登记")
        design = fields(compile_request(row["command"], 0))
        if not row["filtered"]:
            folder = (art/key).resolve()
            if not folder.is_relative_to(art.resolve()):
                raise ValueError("画稿路径越界")
            c = Studio(folder).canvas
            if (c.source["split"] != "val" or c.source["frame_id"] != name
                    or {"style": c.source["style"], **(c.source["direction"] or {})} != design
                    or sha256(c.base.tobytes()).hexdigest() != row["sha256"]):
                raise ValueError("实验记录与成图不一致")
            images[key] = preview(Image.fromarray(c.base))
            with Image.open(folder/"initial.png") as draft:
                if draft.size != (c.base.shape[1], c.base.shape[0]) or draft.mode != "RGB":
                    raise ValueError("起稿格式与画布不符")
                drafts[key] = preview(draft)
        trio = ideas.setdefault(name, {}).setdefault(text, {})
        if provider in trio:
            raise ValueError("重复提案")
        trio[provider] = {"image": None if row["filtered"] else key, "command": row["command"],
                          "sha256": row.get("sha256")}
    for group in ideas.values():
        if set(group) != set(EXAMPLES) or any(len(t) != 3 for t in group.values()):
            raise ValueError("实验尚未完成")
    for name, stats in comparison["rows"].items():
        if not re.fullmatch(r"[\w-]+", name):
            raise ValueError("无效人物编号")
        a, b = [Studio(portraits/name/k) for k in ("poster", "focus")]
        if any(s.canvas.source["split"] != "val" or s.canvas.source["frame_id"] != name for s in (a, b)):
            raise ValueError("人物或划分不符")
        trial, quiet = a.trial(compile_request("背景安静一点，人物不动，眼睛不要动", 0))
        with Image.open(focus/f"{name}.png") as im:
            if stats["checks"] != trial["checks"] or not np.array_equal(quiet, np.asarray(im)):
                raise ValueError("重新试画与记录不符")
        overlay = a.canvas.base.copy()
        if a.canvas.background is None:
            raise ValueError("没有可写背景")
        mask = a.canvas.background & ~a.canvas.lock
        overlay[mask] = (0.25*overlay[mask]+0.75*np.array([30, 224, 167])).astype(np.uint8)
        edits[name] = {"stats": stats, "images": [preview(Image.fromarray(im)) for im in (
            a.canvas.base, b.canvas.base, quiet, overlay)]}
    data = json.dumps({"images": images, "drafts": drafts, "ideas": ideas, "edits": edits},
                      ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    page = Path(__file__).with_name("advisers.html").read_text(encoding="utf-8")
    with out.open("x", encoding="utf-8") as stream:
        stream.write(page.replace("__DATA__", data))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("art", "portraits", "focus", "out"):
        cli.add_argument(key, type=Path)
    export(**vars(cli.parse_args()))
