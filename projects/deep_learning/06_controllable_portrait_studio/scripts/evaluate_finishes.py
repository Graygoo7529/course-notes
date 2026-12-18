"""从六配方工程的 V1 分支比较加笔和材质层。只在临时副本预览、确认、清除和撤销。"""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image

from portrait_studio.studio import Studio


CASES = {"light": "头发稍微有层次", "depth": "头发更有层次",
         "fullness": "头发更浓密", "shine": "给头发加高光"}


def measure(studio: Studio, out: Path) -> dict:
    c = studio.canvas
    if c.source["split"] != "val" or c.background is None:
        raise ValueError("需要六配方验证作品")
    studio.checkout(1)
    original = studio.current_image()
    writable = c.hair & ~c.lock
    size = (192, 240)
    mask = np.asarray(Image.fromarray(writable.astype("uint8")*255).resize(size, Image.Resampling.BOX)) >= 128
    ref = np.asarray(Image.fromarray(original).resize(size, Image.Resampling.BOX), dtype=float)
    row: dict = {"medium": c.source["medium"]}
    out.mkdir(parents=True)
    Image.fromarray(original).save(out/"original.png")

    def compare(key: str, after: np.ndarray) -> None:
        if not np.array_equal(after[~writable], original[~writable]):
            raise ValueError("原尺寸选区外或保护区变化")
        delta = np.asarray(Image.fromarray(after).resize(size, Image.Resampling.BOX), dtype=float)-ref
        diff = np.abs(delta).mean(axis=2)
        row[key+"_area"] = float((diff[mask] >= 10).mean()*100)
        row[key+"_mae"] = float(diff[mask].mean())
        row[key+"_signed"] = float(delta[mask].mean())
        Image.fromarray(after).save(out/f"{key}.png")

    studio.checkout(2)
    compare("add20", studio.current_image())
    studio.checkout(1)
    for key, text in CASES.items():
        start = perf_counter()
        try:
            pending = studio.preview_text(text+"，眼睛不要动，背景不变", 1)
        except ValueError as exc:
            row[key+"_rejected"] = str(exc)
            continue
        row[key+"_ms"] = (perf_counter()-start)*1000
        with Image.open(studio.root/"preview.png") as im:
            compare(key, np.array(im))
        if key != "depth":
            studio.cancel(pending["id"])
            continue
        rev = studio.confirm(pending["id"])
        reopened = Studio(studio.root)
        with Image.open(out/"depth.png") as image:
            np.testing.assert_array_equal(reopened.current_image(), np.asarray(image))
        cleared = reopened.preview_text("去掉发束效果", rev)
        reopened.confirm(cleared["id"])
        np.testing.assert_array_equal(reopened.current_image(), original)
        if reopened.undo() != rev or reopened.undo() != 1:
            raise ValueError("分支撤销错误")
        np.testing.assert_array_equal(reopened.current_image(), original)
        row["roundtrip"] = True
    return row


def summarize(rows: list[dict]) -> dict:
    stats = {}
    for medium in ("all", "pencil", "watercolor", "comic"):
        sample = [r for r in rows if "medium" in r and medium in ("all", r["medium"])]
        group = {}
        for key in ("add20", *CASES):
            valid = [r for r in sample if key+"_area" in r]
            if not valid:
                continue
            subjects = {r["frame"] for r in valid}
            per_person = [np.mean([r[key+"_area"] for r in valid if r["frame"] == f]) for f in subjects]
            group[key] = {
                "n": len(valid), "subjects": len(subjects), "subject_median": float(np.median(per_person)),
                **{field: float(np.median([r[key+"_"+field] for r in valid])) for field in ("area", "mae", "signed")},
            }
        stats[medium] = group
    return stats


def run(root: Path, out: Path) -> None:
    report = (root/"report.json").read_bytes()
    out.mkdir(parents=True, exist_ok=False)
    rows: list[dict] = []
    for item in json.loads(report)["rows"]:
        frame, style = item["frame"], item["style"]
        row = {"frame": frame, "style": style, "filtered": item["filtered"]}
        if "edits" in item:
            folder = (root/frame/style).resolve()
            if (not folder.is_relative_to(root.resolve()) or len(folder.relative_to(root.resolve()).parts) != 2
                    or not (out/frame/style).resolve().is_relative_to(out.resolve())):
                raise ValueError("路径越界")
            with TemporaryDirectory(dir=out) as tmp:
                studio = Studio(copytree(folder, Path(tmp)/"copy"))
                row.update(measure(studio, out/frame/style))
        rows.append(row)
    with (out/"cases.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    stats = summarize(rows)
    metrics = {"source": sha256(report).hexdigest(), "cases": CASES, "summary": stats,
               "roundtrip": sum(bool(r.get("roundtrip")) for r in rows)}
    (out/"run.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(stats["all"], "roundtrip", metrics["roundtrip"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.root, args.out)
