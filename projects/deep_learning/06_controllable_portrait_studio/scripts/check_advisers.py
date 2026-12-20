"""独立选择题读原句，不向 Decisions 提供生成式顾问方案。核对分歧，不授权执行。"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from portrait_studio.decisions import MODELS, POLICY, questions, read
from portrait_studio.language import _post

if __package__:
    from .evaluate_advisers import cases
else:
    from evaluate_advisers import cases


MODEL = MODELS["openai"]


def run(out: Path, online: bool, replay: Path | None) -> None:
    tasks = [task for task in cases() if task["group"] != "change"]
    batch = questions(tasks)
    digest = sha256(json.dumps([MODEL, POLICY, batch], ensure_ascii=False).encode()).hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    if online:
        body, usage = _post("decisions", {"model": MODEL, "input": POLICY, "questions": batch})
        data: dict = {"protocol": digest, "usage": usage, "answers": body["answers"]}
        (out/"answers.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        if not replay:
            raise ValueError("请指定 --online 或 --replay")
        data = json.loads(replay.read_bytes())
    if data["protocol"] != digest or not data["usage"]["model"].startswith(MODEL):
        raise ValueError("独立核验协议不符")
    results, counts = [], Counter()
    for case, opinion in zip(tasks, read(batch, data["answers"]), strict=True):
        group = case["group"]
        if group == "stop":
            counts["stop"] += opinion["scope"] == "追问"
        elif group == "mood":
            counts["mood"] += opinion["palette"] == case["expected"]
        elif group == "required":
            counts["required"] += case["expected"].items() <= opinion.items()
        if group in ("required", "mood"):
            counts["permitted"] += opinion["scope"] == "提案"
        results.append({"text": case["text"], "group": group, "opinion": opinion})
    (out/"report.json").write_text(json.dumps({"rows": results, "counts": counts, "usage": data["usage"]},
                                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(len(batch), data["usage"], counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--online", action="store_true", help="同意向 OpenAI Decisions 发送固定开发题，可能计费")
    mode.add_argument("--replay", type=Path)
    run(**vars(cli.parse_args()))
