"""按实际通过的设计去重，逐人物检查预览、重开、改宽、撤销；只改实验副本。"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from portrait_studio.assets import Canvas
from portrait_studio.planning import Layer
from portrait_studio.studio import Studio
if __package__:
    from .design_studio import models, new_work
    from .evaluate_design import checked, validate_record
    from .paint_structure import original, side_window, subjects
    from .train_structure import controls_for, expand_controls, predict
else:
    from design_studio import models, new_work
    from evaluate_design import checked, validate_record
    from paint_structure import original, side_window, subjects
    from train_structure import controls_for, expand_controls, predict


def exercise(path: Path, parent: Canvas, mask: np.ndarray, pending: dict) -> dict:
    work = Studio(path)
    first = work.confirm(pending["id"])
    before = work.current_image()
    np.testing.assert_array_equal(before[~mask], parent.base[~mask])
    edit = work.preview_text("发丝画细35%，位置和间距不变，眼睛不要动", first)
    second = work.confirm(edit["id"])
    reopened = Studio(path)
    after = reopened.current_image()
    np.testing.assert_array_equal(after[~mask], parent.base[~mask])
    if np.any(after < before) or not np.any(after > before):
        raise ValueError("缩细方向不符或无可见变化")
    versions = reopened.status()["versions"]

    def active(index: int):
        v = versions[index]
        return Layer(count=v["count"], width_scale=v["width_scale"],
                     pressure_scale=v["pressure_scale"]).active(reopened.bank)

    original_strokes = active(first)
    if len(original_strokes) != pending["count"]:
        raise ValueError("落笔数与预览不符")
    for a, b in zip(original_strokes, active(second), strict=True):
        if (a.id, a.points, a.opacity) != (b.id, b.points, b.opacity) or abs(b.width/a.width-.65) > 1e-6:
            raise ValueError("笔画不变量或宽度不符")
    if reopened.undo() != first:
        raise ValueError("撤销指针错误")
    np.testing.assert_array_equal(Studio(path).current_image(), before)
    return {"count": pending["count"], "discarded": pending["discarded"], **edit["checks"]}


@torch.inference_mode()
def run(works: Path, portraits: Path, net: Path, pen: Path, replay: Path, out: Path, device: str) -> None:
    if any(out.resolve().is_relative_to(p.resolve()) for p in (works, portraits, net, pen)):
        raise ValueError("输出不能写入源目录")
    data = json.loads(replay.read_bytes())
    validate_record(data)
    goals = {}
    for row in data["rows"]:
        goal = checked(row["text"], row["plan"], row["review"])
        if goal is not None:
            goals.setdefault(goal, []).append(row["text"])
    if not goals:
        raise ValueError("没有可核对的设计")
    structure, brush, weights = models(net, pen, device)
    codes = expand_controls(torch.tensor([controls_for(g) for g in goals], device=device))
    results = []
    report = dict(weights=weights, protocol=data["protocol"], rows=results,
                  designs=[dict(goal=asdict(k), texts=v) for k, v in goals.items()])
    out.mkdir(parents=True, exist_ok=False)
    for person in subjects(works, portraits, None):
        c, labels = original(works, portraits, person)
        records = []
        row = {"frame": person["id"], "trials": records}
        results.append(row)
        try:
            x, mask = side_window(c, labels)
        except ValueError as exc:
            row["rejected"] = str(exc)
            continue
        fields = predict(structure, torch.tensor(x[None], device=device), codes)[0]
        for index, field in enumerate(fields):
            with TemporaryDirectory(dir=out) as tmp:
                path = Path(tmp)/"work"
                try:
                    pending = new_work(path, c, field, mask, brush, report["designs"][index])
                    result = exercise(path, c, mask, pending)
                except ValueError as exc:
                    records.append({"rejected": str(exc)})
                    continue
                records.append(result)
                if index < 3:
                    for v in (1, 2):
                        with Image.open(path/f"v{v}.png") as im:
                            im.save(out/f"{person['id']}-{index}-v{v}.png")
        print(person["id"], sum("rejected" not in r for r in records), "/", len(records), flush=True)
    (out/"run.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), "utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("works", "portraits", "net", "pen", "replay", "out"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    run(**vars(cli.parse_args()))
