"""E8 单稿回放：语言设计 → G1 → Brush → 独立的待确认作品。此入口不联网、不扩散。"""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from portrait_studio.assets import Canvas
from portrait_studio.hairstyle import HairIntent, parse_hair
from portrait_studio.planning import Plan
from portrait_studio.studio import Studio
from portrait_studio.structure import StructureNet
if __package__:
    from .evaluate_design import checked, validate_record
    from .paint_structure import Brush, drawing_parts, original, restore, side_window, subjects
    from .train_structure import controls_for, expand_controls, predict
else:
    from evaluate_design import checked, validate_record
    from paint_structure import Brush, drawing_parts, original, restore, side_window, subjects
    from train_structure import controls_for, expand_controls, predict


def proposal(text: str, replay: Path | None) -> tuple[HairIntent, dict]:
    if replay is None:
        return parse_hair(text), {"origin": "grammar"}
    raw = replay.read_bytes()
    data = json.loads(raw)
    validate_record(data)
    row = next((r for r in data["rows"] if r["text"] == text), None)
    if row is None:
        raise ValueError("没有这条原话的回放记录")
    goal = checked(text, row["plan"], row["review"])
    if goal is None:
        raise ValueError("要求不完整、超出能力或两路意见不一致，请核对后改述")
    return goal, {"origin": "replay", "checks": row["plan"]["checks"],
                  "answers_sha256": sha256(raw).hexdigest()}


def models(net: Path, pen: Path, device: str) -> tuple[StructureNet, Brush, dict]:
    structure, brush = StructureNet(), Brush()
    info = restore(net, structure, "mode", "G1", 42)
    pens = restore(pen, brush, "name", "supervised", 42)
    if not info.get("factorized") or info["encoder"] != "bge" or info["data_sha256"] != pens["data_sha256"]:
        raise ValueError("需要同一版数据训练的 BGE 三因子结构模型和正向画笔")
    hashes = {"structure": sha256((net/"G1-42.pt").read_bytes()).hexdigest(),
              "brush": sha256((pen/"supervised-42.pt").read_bytes()).hexdigest()}
    return structure.to(device), brush.to(device), hashes


def new_work(out: Path, parent: Canvas, field: torch.Tensor, mask: np.ndarray,
             brush: Brush, design: dict) -> dict:
    """底色与笔层分开保存。只在入库前筛一次中心，之后用同一裁剪区、同一批 ID。"""
    if out.exists() or np.any(parent.lock & mask):
        raise ValueError("需要新目录，且侧发窗口不得覆盖锁区")
    base, inside, predicted = drawing_parts(parent.base, field, mask, brush)
    bank = []
    for stroke in predicted:
        x, y = np.floor(np.mean(stroke.points, axis=0)).astype(int)
        if 0 <= x < inside.shape[1] and 0 <= y < inside.shape[0] and inside[y, x]:
            bank.append(stroke)
    np.testing.assert_array_equal(parent.base[~mask], base[~mask])
    source = {**parent.source, "design": design, "parent_rgb": sha256(parent.base.tobytes()).hexdigest(),
              "region_source": "learned-sidehair", "lock_source": parent.source["region_source"]}
    canvas = Canvas(base, inside, parent.lock, source)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        work = Studio.create(Path(tmp)/"work", canvas, bank=tuple(bank))
        pending = work.preview(Plan(0, "build", len(bank)))
        work.root.rename(out)
    return {"id": pending["id"], "count": len(bank), "discarded": len(predicted)-len(bank),
            "checks": pending["checks"]}


@torch.inference_mode()
def run(works: Path, portraits: Path, net: Path, pen: Path, out: Path,
        subject: str, text: str, replay: Path | None, device: str) -> None:
    if any(out.resolve().is_relative_to(root.resolve()) for root in (works, portraits, net, pen)):
        raise ValueError("请在输入目录之外创建独立草稿")
    goal, info = proposal(text, replay)
    person, = subjects(works, portraits, subject)
    c, labels = original(works, portraits, person)
    x, mask = side_window(c, labels)
    structure, brush, hashes = models(net, pen, device)
    code = expand_controls(torch.tensor([controls_for(goal)], device=device))
    field = predict(structure, torch.tensor(x[None], device=device), code)[0, 0]
    info.update(text=text, goal=asdict(goal), weights=hashes)
    pending = new_work(out, c, field, mask, brush, info)
    print(json.dumps({"design": info, "pending": pending}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("works", "portraits", "net", "pen", "out"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--subject", required=True)
    cli.add_argument("--text", required=True, help="侧发要求，保存至新草稿")
    cli.add_argument("--replay", type=Path, help="E8 answers.json；省略时只允许本地受限语法")
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    try:
        run(**vars(cli.parse_args()))
    except (OSError, KeyError, ValueError) as exc:
        cli.error(str(exc))
