"""复核 E6 的原尺寸写回范围，在新画稿上重新解析并试加笔；不复用旧发丝、背景或旧笔库。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from portrait_studio.assets import Canvas, read_mask
from portrait_studio.studio import Studio
if __package__:
    from .evaluate_shapes import GUIDES, PROMPTS, SEEDS, construction
else:
    from evaluate_shapes import GUIDES, PROMPTS, SEEDS, construction


def supplement(allowed: np.ndarray, lock: np.ndarray, original: np.ndarray,
               sketch: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """只补草图确实画过、成稿仍为暗色的位置。补区仅供审阅，不能用来评估分割准确率。"""
    painted = (sketch != original).any(axis=2) & (np.asarray(Image.fromarray(sketch).convert("L")) < 145)
    support = painted & (gray < 145) & allowed & ~lock
    return np.array(Image.fromarray(support).filter(ImageFilter.MinFilter(3)))


def rebuild(target: Path, parent: Canvas, image: Image.Image, allowed: np.ndarray, labels: np.ndarray,
            sketch: np.ndarray | None, source: dict) -> dict:
    """在新的允许区内重新定位、加笔、缩细和撤销；绝不把出现暗色本身当成可编辑的证据。"""
    from portrait_studio.parsing import DETAILS, HAIR, PARSER_SHA

    rgb = np.array(image)
    np.testing.assert_array_equal(rgb[~allowed | parent.lock], parent.base[~allowed | parent.lock])
    gray = np.array(image.convert("L"))
    details = Image.fromarray(np.isin(labels, DETAILS)).filter(ImageFilter.MaxFilter(11))
    lock = parent.lock | np.array(details)
    hair = np.array(Image.fromarray(labels == HAIR).filter(ImageFilter.MinFilter(5)))
    hair &= allowed & (gray < 175) & ~lock
    row: dict = {}
    if sketch is not None:
        extra = supplement(allowed, lock, parent.base, sketch, gray)
        row["supplement"] = int((extra & ~hair).sum())
        hair |= extra
    row.update(hair=int(hair.sum()), extension=int((hair & ~parent.hair).sum()))
    if not hair.any():
        return {**row, "rejected": "未检测到可靠发区"}
    source = {**source, "split": "val", "medium": "pencil", "parser_sha256": PARSER_SHA,
              "region_source": "redraw-guide" if sketch is not None else "redraw-parser"}
    studio = Studio.create(target, Canvas(rgb, hair, lock, source), min_strokes=0)
    overlay = rgb.copy()
    overlay[hair] = (0.5*rgb[hair]+[0, 130, 90]).astype(np.uint8)
    overlay[lock] = (0.5*rgb[lock]+[125, 20, 20]).astype(np.uint8)
    Image.fromarray(overlay).save(target/"regions.png")
    if len(studio.bank) < 80:
        return {**row, "rejected": "候选不足 80 笔"}
    a = studio.preview_text("头发画八十笔", 0)
    studio.confirm(a["id"])
    thick = studio.current_image()
    b = studio.preview_text("发丝画细35%，位置和间距不变", 1)
    studio.confirm(b["id"])
    reopened = Studio(target)
    thin = reopened.current_image()
    np.testing.assert_array_equal(thin[~hair], rgb[~hair])
    np.testing.assert_array_equal(thick[~hair], rgb[~hair])
    changed = np.any(thin != thick, axis=2)
    row.update(changed=int(changed.sum()), changed_beyond_old_hair=int((changed & ~parent.hair).sum()),
               changed_below_300=int(changed[300:].sum()))
    if reopened.undo() != 1:
        raise ValueError("撤销失败")
    np.testing.assert_array_equal(reopened.current_image(), thick)
    reopened.checkout(2)
    return row


def check(root: Path, run: Path, out: Path, weight: Path, *, with_guide: bool = False) -> None:
    from portrait_studio.parsing import load_parser, parse

    parser = load_parser(weight, "cuda")
    data = json.loads((run/"run.json").read_text(encoding="utf-8"))
    data["with_guide"] = with_guide
    expected = {(f, g, s, m) for f in GUIDES for g in PROMPTS for s in SEEDS for m in ("plain", "guided")}
    out.mkdir(parents=True, exist_ok=False)
    for row in data["rows"]:
        frame, goal, seed, method = (row[k] for k in ("frame", "goal", "seed", "method"))
        expected.remove((frame, goal, seed, method))
        if row["filtered"]:
            continue
        parent = Studio(root/frame/"pencil")
        guide = GUIDES[frame]
        if sha256((parent.root/"base.png").read_bytes()).hexdigest() != guide.digest:
            raise ValueError("对照底稿不匹配")
        c = parent.canvas
        folder = run/frame/goal
        allowed = read_mask(folder/"mask.png")
        expected_mask, sketch = construction(parent, guide, goal)
        np.testing.assert_array_equal(allowed, expected_mask)
        np.testing.assert_array_equal(np.array(Image.open(folder/"guide.png")), sketch)
        image = Image.open(folder/f"{method}-{seed}.png").convert("RGB")
        gray = np.array(image.convert("L"))
        original = np.array(Image.fromarray(c.base).convert("L"))
        y = np.indices(gray.shape)[0]
        if goal == "length":
            sides = allowed & (y > guide.chin-120) & (y < guide.chin-20) & (original > 160)
            row["side_dark_pct"] = float((gray[sides] < 105).mean()*100)

        # 保留父稿锁区，追加新稿五官。无引导组不能借用几何草稿。
        use_guide = with_guide and method == "guided"
        source = dict(frame_id=frame, parent_sha256=guide.digest, goal=goal, method=method, seed=seed)
        target = out/frame/goal/f"{method}-{seed}"
        row.update(rebuild(target, c, image, allowed, parse(parser, image), sketch if use_guide else None, source))
    if expected:
        raise ValueError("缺少重绘对照")
    (out/"checks.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    for goal in PROMPTS:
        for method in ("plain", "guided"):
            rows = [r for r in data["rows"] if r["goal"] == goal and r["method"] == method]
            valid = [r for r in rows if "changed" in r]
            print(goal, method, len(valid), "/", len(rows), "beyond old hair",
                  [r["changed_beyond_old_hair"] for r in valid],
                  "dark %" if goal == "length" else "", [round(r["side_dark_pct"], 2) for r in rows if "side_dark_pct" in r])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("run", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--parser", type=Path, required=True)
    cli.add_argument("--with-guide", action="store_true", help="对有几何起稿的分支，以草稿和成图重合的暗部补充发区")
    args = cli.parse_args()
    check(args.root, args.run, args.out, args.parser, with_guide=args.with_guide)
