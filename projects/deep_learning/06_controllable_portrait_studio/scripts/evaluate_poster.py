"""黄底漫画的背景提案：对照原留白、扩展留白和双色网点。绝不改写工程掩膜。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from portrait_studio.assets import Canvas
from portrait_studio.drawing import backdrop, write_region
from portrait_studio.studio import Studio


def propose_paper(canvas: Canvas, labels: np.ndarray) -> np.ndarray:
    """以现有背景为种子，只吸纳相连、近色、没有被明确保护的像素。"""
    import cv2

    if (canvas.background is None or canvas.source.get("medium") != "comic"
            or labels.shape != canvas.lock.shape or labels.dtype != np.uint8 or labels.max() >= 19):
        raise ValueError("需要已配准的 19 类标签与漫画背景")
    bg = canvas.background & ~canvas.lock
    if not bg.any() or (labels[bg] != 0).any():
        raise ValueError("原背景与照片不匹配")
    hue, saturation, value = cv2.cvtColor(canvas.base, cv2.COLOR_RGB2HSV).transpose(2, 0, 1)
    ref = np.median(hue[bg])
    if not 15 <= ref <= 30 or np.median(saturation[bg]) < 120:
        raise ValueError("不是本实验的高饱和黄底")
    near = (np.abs(hue.astype(float)-ref) < 11) & (saturation > 80) & (value > 150)
    # 照片头发、成图黄底的分歧也可提议；不跨过工程发区、五官或照片中的皮肤和衣领。
    eligible = near & np.isin(labels, (0, 13)) & ~canvas.hair & ~canvas.lock
    _, groups = cv2.connectedComponents(eligible.astype("uint8"))
    # 旧掩膜可能包含颈部和黄色衣服。限定本批上方有留空的构图，不跨过衣领墨线。
    seeds = np.intersect1d(groups[bg & eligible], groups[0])
    if not seeds.size:
        raise ValueError("没有从上边界连到原背景的可靠黄底")
    return np.isin(groups, seeds)


def poster(labels: np.ndarray) -> np.ndarray:
    """用眼中点和眼距设计偏心圆，圆内外分别用暖色、冷色网点。"""
    eyes = []
    for k in (4, 5):
        yy, xx = np.nonzero(labels == k)
        if len(xx) < 10:
            raise ValueError("未可靠定位双眼")
        eyes.append((float(xx.mean()), float(yy.mean())))
    (x1, y1), (x2, y2) = sorted(eyes)
    d = x2-x1
    if not 0.18*labels.shape[1] < d < 0.36*labels.shape[1] or abs(y2-y1) > 0.15*d:
        raise ValueError("双眼未可靠对齐")
    y, x = np.indices(labels.shape)
    radius = np.hypot(x-(x1+x2)/2+0.22*d, y-(y1+y2)/2+0.14*d)/d
    circle = radius < 1.89
    dots = ((x+y) % 10-5)**2 + ((x-y) % 10-5)**2 < 5
    pigment = np.where(circle[..., None], [248, 73, 52], [38, 163, 168])
    pigment[circle & dots] = [254, 162, 65]
    pigment[~circle & dots] = [20, 133, 147]
    pigment[~circle & (radius < 1.94)] = [255, 223, 150]
    return pigment.astype("uint8")


def compare(c: Canvas, labels: np.ndarray, folder: Path) -> dict:
    mask = propose_paper(c, labels)
    assert c.background is not None
    bg = c.background & ~c.lock
    extra = mask & ~bg
    removed = bg & ~mask
    old = backdrop(c.base, bg, "white")
    white = write_region(c.base, np.full_like(c.base, 255), mask, c.lock)
    print_art = write_region(c.base, poster(labels), mask, c.lock)
    fixed = c.lock | c.hair | ~np.isin(labels, (0, 13)) | ~mask
    for result in (white, print_art):
        np.testing.assert_array_equal(result[fixed], c.base[fixed])
    folder.mkdir(parents=True)
    for key, array in (("extra", extra), ("removed", removed), ("mask", mask),
                       ("white", white), ("poster", print_art)):
        Image.fromarray(array).save(folder/f"{key}.png")
    Image.fromarray(np.concatenate([c.base, old, white, print_art], axis=1)).save(folder/"board.png")
    return {"old": int(bg.sum()), "extra": int(extra.sum()), "removed": int(removed.sum()),
            "photo_hair": int((extra & (labels == 13)).sum()),
            "extra_pct": float(extra.mean()*100)}


def run(portraits: Path, works: Path, out: Path) -> None:
    manifest = json.loads((portraits/"run.json").read_bytes())
    hashes = {s["id"]: s["photo_sha256"] for s in manifest["subjects"]}
    data = json.loads((works/"report.json").read_bytes())
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for item in data["rows"]:
        frame, style = item["frame"], item["style"]
        if style not in ("comic", "bold"):
            continue
        if frame not in hashes or not frame.isascii() or not frame.replace("-", "").isalnum():
            raise ValueError("无效的验证人物编号")
        row = {"frame": frame, "style": style, "filtered": item["filtered"]}
        rows.append(row)
        if item["filtered"]:
            continue
        c = Studio(works/frame/style).canvas
        if (c.source["split"] != "val" or c.source["style"] != style or c.source["frame_id"] != frame
                or c.source["photo_sha256"] != hashes[frame] or c.source["parser_sha256"] != manifest["parser_sha256"]
                or sha256(c.base.tobytes()).hexdigest() != item["rgb_sha256"]):
            raise ValueError("底稿或解析来源不匹配")
        with Image.open(portraits/frame/"labels.png") as im:
            labels = np.array(im)
        row.update(compare(c, labels, out/frame/style))
    (out/"cases.json").write_text(json.dumps(rows, indent=2), "utf-8")
    for style in ("comic", "bold"):
        sample = [r for r in rows if r["style"] == style and not r["filtered"]]
        if sample:
            print(style, len(sample), {k: float(np.median([r[k] for r in sample]))
                                       for k in ("extra", "removed", "photo_hair", "extra_pct")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("portraits", type=Path)
    cli.add_argument("works", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.portraits, args.works, args.out)
