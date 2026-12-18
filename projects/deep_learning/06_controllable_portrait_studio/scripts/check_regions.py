"""对照 V0、背景留白、发束层次、两者组合。只在六配方验证工程的临时副本上预览。"""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from portrait_studio.studio import Studio


BACKGROUND = "背景留白"
HAIR = "头发更有层次"
STYLES = ("pencil", "soft", "watercolor", "wash", "comic", "bold")


def compare(studio: Studio, photo_bg: np.ndarray, output: Path) -> dict:
    studio.checkout(0)
    base = studio.current_image()
    c = studio.canvas
    if c.background is None or photo_bg.shape != c.hair.shape or not photo_bg.any():
        raise ValueError("缺少背景参照或工程选区")
    bg, hair = c.background & ~c.lock, c.hair & ~c.lock
    if (bg & ~photo_bg).any():
        raise ValueError("本对照要求可写背景包含于照片背景")

    def preview(text: str, allowed: np.ndarray) -> np.ndarray:
        pending = studio.preview_text(text + "，眼睛不要动", 0)
        with Image.open(studio.root / "preview.png") as im:
            pixels = np.array(im)
        studio.cancel(pending["id"])
        np.testing.assert_array_equal(pixels[~allowed], base[~allowed])
        if not pending["protect_eyes"] or np.array_equal(pixels, base):
            raise AssertionError("未保留保护条件或修改无效")
        return pixels

    b = preview(BACKGROUND, bg)
    h = preview(HAIR, hair)
    both = preview(f"{BACKGROUND}，{HAIR}", bg | hair)
    # 互斥区域应当能逐像素拼回组合结果，而不只是总变化量相等。
    np.testing.assert_array_equal(both, np.where(bg[..., None], b, h))
    np.testing.assert_array_equal(studio.current_image(), base)
    Image.fromarray(np.concatenate([base, b, h, both], axis=1)).save(output)
    return {
        "background_retained_pct": float(100 * bg.sum() / photo_bg.sum()),
        "background_mae": float(np.abs(b[bg].astype(float) - base[bg]).mean()),
    }


def paired_medians(rows: list[dict], common: set[str]) -> dict:
    result = {}
    for style in STYLES:
        paired = [r for r in rows if r["style"] == style and r["frame"] in common]
        if paired:
            result[style] = {k: float(np.median([r[k] for r in paired]))
                             for k in ("background_retained_pct", "background_mae")}
    return result


def run(portraits: Path, works: Path, out: Path) -> None:
    manifest = (portraits / "run.json").read_bytes()
    report = (works / "report.json").read_bytes()
    data, batch = json.loads(manifest), json.loads(report)
    subjects = {r["id"]: r["photo_sha256"] for r in data["subjects"]}
    cases = {(r["frame"], r["style"]): r for r in batch["rows"]}
    if (not subjects or len(subjects) != len(data["subjects"]) or len(cases) != len(batch["rows"])
            or set(cases) != {(f, s) for f in subjects for s in STYLES}):
        raise ValueError("人物或配方不匹配，不能省略过滤记录")
    if any(out.resolve().is_relative_to(source.resolve()) for source in (portraits, works)):
        raise ValueError("结果目录不能写入原验证目录")
    common = set(subjects)
    out.mkdir(parents=True, exist_ok=False)
    rows: list[dict] = []
    cloth = []
    for frame, digest in subjects.items():
        if not frame.isascii() or not frame.replace("-", "").isalnum():
            raise ValueError("无效的验证人物编号")
        with Image.open(portraits / frame / "labels.png") as im:
            labels = np.array(im)
        if labels.ndim != 2 or labels.dtype != np.uint8 or labels.max() >= 19:
            raise ValueError("需要 19 类照片解析图")
        cloth.append(float(100 * (labels == 18).mean()))
        for style in STYLES:
            item = cases[frame, style]
            row: dict = {"frame": frame, "style": style, "cloth_pct": cloth[-1],
                         "filtered": item["filtered"], "rejected": item.get("rejected", "")}
            rows.append(row)
            if row["filtered"] or row["rejected"]:
                common.discard(frame)
                continue
            folder = (works / frame / style).resolve()
            if folder.parent.parent != works.resolve():
                raise ValueError("工程目录越界")
            with TemporaryDirectory(dir=out) as tmp:
                studio = Studio(copytree(folder, Path(tmp) / "copy"))
                c = studio.canvas
                if (c.source["split"] != "val" or c.source["frame_id"] != frame or c.source["style"] != style
                        or c.source["photo_sha256"] != digest or c.source["parser_sha256"] != data["parser_sha256"]
                        or c.source["split_sha256"] != data["split_sha256"]
                        or sha256(c.base.tobytes()).hexdigest() != item["rgb_sha256"]):
                    raise ValueError("照片、解析模型或底稿与记录不符")
                row.update(compare(studio, labels == 0, out / f"{frame}-{style}.png"))

    with (out / "cases.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "requested": len(rows), "completed": sum("background_mae" in r for r in rows),
        "filtered": sum(r["filtered"] for r in rows), "rejected": sum(bool(r["rejected"]) for r in rows),
        "common": sorted(common), "cloth_median_pct": float(np.median(cloth)),
        "cloth_under_1pct": sum(p < 1 for p in cloth),
        "paired_medians": paired_medians(rows, common),
    }
    config = {"portraits_sha256": sha256(manifest).hexdigest(), "works_sha256": sha256(report).hexdigest(),
              "base": 0, "background": BACKGROUND, "hair": HAIR}
    for name, result in (("run", config), ("summary", summary)):
        (out / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")
    print(summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("portraits", type=Path, help="09 的验证标签与 run.json")
    cli.add_argument("works", type=Path, help="10 的六配方作品与 report.json")
    cli.add_argument("out", type=Path, help="新的结果目录")
    args = cli.parse_args()
    run(args.portraits, args.works, args.out)
