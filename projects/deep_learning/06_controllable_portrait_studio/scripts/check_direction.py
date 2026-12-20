"""从已生成的配对作品复核：冷暖设计重生成与只改背景，哪条路径会改动五官？"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from portrait_studio.application import Workshop
from portrait_studio.studio import Studio


def difference(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        raise ValueError("缺少参照区")
    return float(np.abs(a[mask].astype(float)-b[mask]).mean())


def check(root: Path, out: Path) -> dict:
    report = (root/"report.json").read_bytes()
    groups = {}
    edits = Counter()
    results = []
    out.mkdir(parents=True, exist_ok=False)
    for row in json.loads(report)["rows"]:
        if row["filtered"]:
            continue
        frame, style, paper, palette = (row[k] for k in ("frame", "style", "paper", "palette"))
        path = (root/frame/f"{style}-{palette}-{paper}").resolve()
        if not path.is_relative_to(root.resolve()) or len(path.relative_to(root.resolve()).parts) != 2:
            raise ValueError("作品路径越界")
        original = Studio(path)
        source = original.canvas.source
        if (source["style"] != style or source["direction"] != {"palette": palette, "paper": paper}
                or sha256(original.canvas.base.tobytes()).hexdigest() != row["rgb_sha256"]):
            raise ValueError("作品与实验记录不符")
        groups.setdefault((frame, style, paper), {})[palette] = path
        with TemporaryDirectory(dir=out) as tmp:
            app = Workshop(Path(tmp))
            copy = copytree(path, Path(tmp)/"work")
            # 每一幅都尝试，禁止因无笔库而事先剔除失败。
            result = app.preview("work", 0, "头发画20笔，眼睛不要动")
            if result["status"] == "refused":
                edits[result["reason"]] += 1
                continue
            token = result["candidate"]["id"]
            if app.confirm("work", token)["current"] != 1:
                raise ValueError("新增笔层未确认")
            thin = app.preview("work", 1, "把这些发丝画细35%，位置和间距不变，眼睛不要动")
            if app.confirm("work", thin["candidate"]["id"])["current"] != 2:
                raise ValueError("缩细未确认")
            reopened = Studio(copy)
            if reopened.status()["versions"][2]["width_scale"] != 0.65:
                raise ValueError("改宽倍率错误")
            fixed = ~original.canvas.hair | original.canvas.lock
            np.testing.assert_array_equal(original.canvas.base[fixed], reopened.current_image()[fixed])
            if app.undo("work", 2) != 1:
                raise ValueError("撤销未回到加笔版本")
            with Image.open(copy/"v1.png") as im:
                np.testing.assert_array_equal(Studio(copy).current_image(), np.asarray(im))
            edits["passed"] += 1

    for (frame, style, paper), pair in groups.items():
        if not {"warm", "cool"} <= pair.keys():
            continue
        warm = Studio(pair["warm"])
        cool = Studio(pair["cool"])
        a, b = warm.canvas, cool.canvas
        for key in ("frame_id", "seed", "prompt", "strength", "adapter_sha256", "generator_sha256"):
            if a.source[key] != b.source[key]:
                raise ValueError(f"配对条件不一致：{key}")
        with Image.open(pair["warm"]/"initial.png") as x, Image.open(pair["cool"]/"initial.png") as y:
            before = difference(np.asarray(x), np.asarray(y), a.lock)
        with TemporaryDirectory(dir=out) as tmp:
            work = Studio(copytree(pair["warm"], Path(tmp)/"work"))
            local = work.preview_text("背景偏冷一点，人物不动，眼睛不要动", 0)
            with Image.open(work.root/"preview.png") as image:
                preview = np.asarray(image)
            if a.background is None or difference(a.base, preview, ~a.background | a.lock) != 0:
                raise ValueError("局部调整越过背景或缺少选区")
            work.cancel(local["id"])
            results.append({"frame": frame, "style": style, "paper": paper,
                            "initial": before, "global": difference(a.base, b.base, a.lock),
                            "local": difference(a.base, preview, a.lock),
                            "background": difference(a.base, preview, a.background)})
    summary = {}
    for style in ("wash", "comic"):
        sample = [r for r in results if r["style"] == style]
        people = sorted({r["frame"] for r in sample})
        summary[style] = {"pairs": len(sample), "people": len(people),
                          "changed": sum(r["global"] > 0 for r in sample)}
        if people:
            for key in ("initial", "global", "local", "background"):
                summary[style][key] = float(np.mean([
                    np.mean([r[key] for r in sample if r["frame"] == person]) for person in people
                ]))
    record = {"source": sha256(report).hexdigest(), "edits": dict(edits), "summary": summary, "pairs": results}
    (out/"checks.json").write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    record = check(args.root, args.out)
    print(record["edits"], record["summary"])
