"""复核两项局部罩染对照：在素描上保留改宽，在侧发内缘逐渐收色。不调用生成模型。"""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from portrait_studio.finish import design, paint_finish
from portrait_studio.hairstyle import Landmarks
from portrait_studio.planning import Layer
from portrait_studio.studio import Studio


def record(folder: Path | None, name: str, pixels: np.ndarray) -> str:
    """逐图登记像素摘要，只为论文示例另存无标注原图。"""
    if folder is not None:
        Image.fromarray(pixels).save(folder / f"{name}.png")
    return sha256(pixels.tobytes()).hexdigest()


def compare_width(work: Path, folder: Path | None = None) -> dict:
    """从同一 V1 分支；移除材质是一条新指令，不是撤销到上色前。"""
    with TemporaryDirectory() as tmp:
        studio = Studio(copytree(work, Path(tmp) / "copy"))
        studio.checkout(1)
        c = studio.canvas
        bank = studio.bank
        initial = Layer(**json.loads(studio.index.read_bytes())["versions"][1]["layer"])
        if c.source["medium"] != "pencil" or initial.finish != "none" or initial.width_scale != 1:
            raise ValueError("需要尚未改宽、未附材质的素描 V1")
        original = studio.current_image()
        fixed = ~c.hair | c.lock
        pens = initial.active(bank)
        row: dict = {"pens": len(pens), "original": record(folder, "original", original)}
        rev = 1
        for key, text, width, finish in (
            ("glaze", "只把头发画成水彩罩染，笔数不变，眼睛不要动", 1, "glaze"),
            ("thin", "画细35%", .65, "glaze"),
            ("clear", "去掉发束效果", .65, "none"),
            ("direct", "画细35%", .65, "none"),
        ):
            if key == "direct":
                rev = studio.checkout(1)
            pending = studio.preview_text(text, rev)
            rev = studio.confirm(pending["id"])
            studio = Studio(studio.root)
            actual = Layer(**pending["layer"])
            expected = replace(initial, width_scale=width, finish=finish, strength=2 if finish == "glaze" else 0)
            if actual != expected or studio.bank != bank or studio.canvas.source["medium"] != "pencil":
                raise ValueError(f"{key} 改动了预期之外的图层或笔库")
            strokes = tuple(replace(b, width=b.width * width) for b in pens)
            if actual.active(studio.bank) != strokes:
                raise ValueError(f"{key} 未保留同一批笔的路径、墨量或指定宽度")
            image = studio.current_image()
            np.testing.assert_array_equal(image[fixed], original[fixed])
            row[key] = {**pending["checks"], "pixels": record(folder, key, image)}
        if row["direct"]["pixels"] != row["clear"]["pixels"]:
            raise ValueError("移除罩染后与直接缩线不一致")
        return row


def compare_edge(studio: Studio, folder: Path | None = None) -> dict:
    """在未叠加笔层的同一底稿上，仅开关侧发内缘的渐入权重。"""
    c = studio.canvas
    hair = c.hair & ~c.lock
    head = Landmarks(**c.source["sidehair"])
    distance = head.side_distance(hair.shape[1])
    edge = hair & (distance >= 0) & (distance < .1)
    outer = hair & (distance >= .5)
    if not edge.any() or not outer.any():
        raise ValueError("侧发内缘或外侧观察区为空")
    recipe = design("glaze", 2, "pencil")
    standard = paint_finish(c.base, hair, recipe)
    tapered = paint_finish(c.base, hair, recipe, sidehair=head)
    np.testing.assert_array_equal(standard[~hair], c.base[~hair])
    np.testing.assert_array_equal(tapered[~hair], c.base[~hair])
    outer_changed = int(np.any(tapered[outer] != standard[outer], axis=1).sum())
    if outer_changed:
        raise ValueError("收色改变了过渡带以外的颜色")
    ref = c.base[edge].astype(float)
    return {
        "base": record(folder, "base", c.base),
        "standard": record(folder, "standard", standard),
        "tapered": record(folder, "tapered", tapered),
        "edge_pixels": int(edge.sum()), "outer_pixels": int(outer.sum()),
        "outer_changed": outer_changed,
        "standard_mae": float(np.abs(standard[edge] - ref).mean()),
        "tapered_mae": float(np.abs(tapered[edge] - ref).mean()),
    }


def checked_work(root: Path, frame: str, key: str, pixels: str) -> Studio:
    path = (root / frame / key).resolve()
    if path.parent.parent != root.resolve():
        raise ValueError("验证工程路径越界")
    studio = Studio(path)
    c = studio.canvas
    if (c.source["split"] != "val" or c.source["medium"] != "pencil" or c.source["frame_id"] != frame
            or sha256(c.base.tobytes()).hexdigest() != pixels):
        raise ValueError(f"验证底稿与记录不符：{frame}/{key}")
    return studio


def run(works: Path, study: Path, out: Path) -> None:
    report = (works / "report.json").read_bytes()
    if out.resolve().is_relative_to(works.resolve()) or any(
        out.resolve().is_relative_to((study / f"side-final-{g}").resolve()) for g in ("previous", "other")
    ):
        raise ValueError("输出目录不能写入源作品")
    out.mkdir(parents=True, exist_ok=False)
    example = "m-024-01"
    widths, edges = [], []
    for item in json.loads(report)["rows"]:
        frame, style = item["frame"], item["style"]
        if style not in ("pencil", "soft"):
            continue
        if item["filtered"] or "edits" not in item:
            raise ValueError(f"缺少 V1：{frame}/{style}")
        studio = checked_work(works, frame, style, item["rgb_sha256"])
        if studio.canvas.source["style"] != style:
            raise ValueError("素描配方与记录不符")
        folder = out if (frame, style) == (example, "pencil") else None
        widths.append({"frame": frame, "style": style, **compare_width(studio.root, folder)})

    # 旧实验每种子有三路，只有直发和波浪建过笔层。保留被过滤的一格，不按完整配对筛人。
    for group in ("previous", "other"):
        root = study / f"side-final-{group}"
        data = json.loads((root / "checks.json").read_bytes())
        if data["group"] != group or data["drafts"]:
            raise ValueError("侧发记录分组或阶段不符")
        for person in data["rows"]:
            frame = person["frame"]
            for trial in person["trials"]:
                for method in ("straight", "wave"):
                    item = trial["methods"][method]
                    key = f"{method}-{trial['seed']}"
                    row = {"frame": frame, "case": key, "filtered": item["filtered"]}
                    if not item["filtered"]:
                        studio = checked_work(root, frame, key, item["sha256"])
                        src = studio.canvas.source
                        if (src["method"], src["seed"], src["sidehair"]) != (method, trial["seed"], person["anchors"]):
                            raise ValueError("侧发几何与记录不符")
                        row.update(compare_edge(studio, out if (frame, key) == (example, "wave-1024") else None))
                    edges.append(row)
    result = {"source": sha256(report).hexdigest(), "widths": widths, "edges": edges}
    (out / "checks.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"素描 {len(widths)} 份，侧发 {sum(not r['filtered'] for r in edges)}/{len(edges)} 张")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("works", type=Path, help="六配方验证工程")
    cli.add_argument("study", type=Path, help="含 side-final-previous、side-final-other 的早期侧发实验目录")
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.works, args.study, args.out)
