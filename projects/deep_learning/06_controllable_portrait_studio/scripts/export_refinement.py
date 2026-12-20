"""生成 S5 离线交互样机。只用验证画稿，核对像素，不嵌入原照、路径、凭据或公开人物。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from portrait_studio.adviser import MODELS as ADVISERS
from portrait_studio.decisions import MODELS as DECISIONS
from portrait_studio.studio import Studio
if __package__:
    from .export_intent import preview
else:
    from export_intent import preview


def export(eyes: Path, paper: Path, out: Path) -> None:
    subjects = ["f1-014-01", "m-010-01", "m-061-01", "m-082-01"]
    sketches, comics = [], []
    for row in json.loads((eyes/"report.json").read_bytes())["rows"]:
        person, seed = row["subject"], row["seed"]
        if person not in subjects or (person != subjects[0] and seed != 42):
            continue
        versions = {}
        for key in ("normal", "gentle", "narrow", "fused"):
            metrics = row["results"][key]
            if metrics is None:
                raise ValueError("展示样例缺少有效对照，不补抽")
            with Image.open(eyes/person/f"{int(seed)}-{key}.png") as im:
                if sha256(im.tobytes()).hexdigest() != metrics["sha256"]:
                    raise ValueError("素描摘要不符")
                versions[key] = {"image": preview(im), "mae": metrics["mae"], "glasses": metrics["glasses"]}
        sketches.append({"label": f"{person} · {seed}", "versions": versions})
    records = json.loads((paper/"report.json").read_bytes())
    if records["source"] != "val":
        raise ValueError("只导出验证稿")
    for name, row in records["rows"].items():
        if not name.replace("-", "").isalnum() or not row["reviewed"]:
            raise ValueError("缺少验证人物或补充选区")
        studio = Studio(paper/name)
        c = studio.canvas
        if c.source["split"] != "val" or c.source["frame_id"] != name:
            raise ValueError("划分或人物不符")
        _, overlay = studio.paper_review(0)
        data = {"label": name, "original": preview(Image.fromarray(c.base)), "overlay": preview(overlay)}
        for key in ("normal", "reviewed"):
            item = row[key]
            with Image.open(studio.root/f"v{int(item['revision'])}.png") as im:
                info = json.loads(studio.index.read_bytes())["versions"][item["revision"]]
                if info["checks"] != item["checks"] or sha256(im.tobytes()).hexdigest() != info["pixels"]:
                    raise ValueError("试画与版本不符")
                np.testing.assert_array_equal(np.asarray(im)[c.lock], c.base[c.lock])
                data[key] = {"image": preview(im), "coverage": item["coverage"], "checks": item["checks"]}
        comics.append(data)
    payload = json.dumps({"sketches": sketches, "comics": comics, "advisers": ADVISERS, "decisions": DECISIONS},
                         ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("refinement.html").read_text("utf-8")
    with out.open("x", encoding="utf-8") as page:
        page.write(template.replace("__DATA__", payload))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("eyes", "paper", "out"):
        cli.add_argument(arg, type=Path)
    export(**vars(cli.parse_args()))
