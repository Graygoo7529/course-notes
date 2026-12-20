"""用固定验证原帧重放本地和商用提案。只执行本地核对后的整画指令，不联网。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from portrait_studio.commands import compile_request
from portrait_studio.intent import fields
from portrait_studio.studio import Studio

if __package__:
    from .evaluate_advisers import cases, score, validate_record
    from .evaluate_intent import AUTUMN
else:
    from evaluate_advisers import cases, score, validate_record
    from evaluate_intent import AUTUMN


# 读过提案后选用的示例，不按出图与否换人。包含两种媒介分歧、一组相同设计和完整演示句。
EXAMPLES = (AUTUMN, "清晨的海面还有寒意", "壁炉旁的火焰照暖了画面", "像月光下结冰的湖",
            "夜幕下闪亮的赛博都市", "想起竹林深处的凉意")


def plans(local: Path, openai: Path, gemini: Path) -> dict:
    tasks = cases()
    proposals = {t: {} for t in EXAMPLES}
    for row in json.loads(local.read_bytes())["rows"]:
        if row["text"] in proposals:
            proposals[row["text"]]["local"] = row["result"]
    for name, path in (("openai", openai), ("gemini", gemini)):
        data = json.loads(path.read_bytes())
        validate_record(data)
        if data["provider"] != name:
            raise ValueError("提案与当前协议不符")
        for case, answer in zip(tasks, data["answers"], strict=True):
            if case["text"] in proposals:
                proposals[case["text"]][name] = score(case, answer)["result"]
    for trio in proposals.values():
        if set(trio) != {"local", "openai", "gemini"}:
            raise ValueError("缺少对照组")
        for plan in trio.values():
            if plan["status"] != "proposal":
                raise ValueError("追问或拒绝不能作为设计")
            fields(compile_request(plan["command"], 0))
    return proposals


def run(out: Path, baseline: Path, parser: Path, local: Path, openai: Path, gemini: Path) -> None:
    from portrait_studio.paint import Painter
    from portrait_studio.validation import validation_pairs

    groups = plans(local, openai, gemini)
    out.mkdir(parents=True, exist_ok=False)
    frames = validation_pairs(baseline)
    painter = Painter(baseline, parser)
    cache, rows = {}, []
    for frame in (frames[0], frames[2]):
        prepared = painter.prepare(frame)
        for text, trio in groups.items():
            for adviser, plan in trio.items():
                request = compile_request(plan["command"], 0)
                key = frame.subject, request
                if key not in cache:
                    folder = out/f"work-{len(cache):03d}"
                    result = painter.paint(prepared, request, folder)
                    item: dict = {"filtered": result["filtered"], "trial": folder.name}
                    if not result["filtered"]:
                        studio = Studio(folder)
                        item["sha256"] = sha256(studio.canvas.base.tobytes()).hexdigest()
                        prepared.compose(request)[1].save(folder/"initial.png")
                    cache[key] = item
                rows.append({"text": text, "frame": frame.subject, "provider": adviser,
                             "command": plan["command"], **cache[key]})
        tmp = out/"report.tmp"
        tmp.write_text(json.dumps({"rows": rows, "calls": len(cache),
                                   "filtered": sum(i["filtered"] for i in cache.values())},
                                  ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(out/"report.json")
        print(frame.subject, len(rows), len(cache), "unique", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "baseline", "parser", "local", "openai", "gemini"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
