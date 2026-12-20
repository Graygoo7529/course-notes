"""同题比较两位文字顾问；只发送内置开发短句和必要的上一份规范设计，不发送图像或答案。"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random

from portrait_studio.adviser import (MODELS, SCHEMA, ask, checked, matches_constraints, parse_plan,
                                     policy, validate_batch, validate_usage)
from portrait_studio.art import medium
from portrait_studio.commands import compile_request
from portrait_studio.intent import command, fields, read_intent

if __package__:
    from .evaluate_intent import AUTUMN, MOODS, PATCHES, REQUIRED, STOPS
else:
    from evaluate_intent import AUTUMN, MOODS, PATCHES, REQUIRED, STOPS


def cases() -> list[dict]:
    data: list[dict] = [dict(group="mood", text=text, expected=ref) for ref, texts in MOODS.items() for text in texts]
    data.extend(dict(group="required", text=t, expected=ref) for t, ref in REQUIRED)
    data.extend(dict(group="stop", text=t) for t in STOPS)
    for name, text, patch in PATCHES:
        base = fields(compile_request(name, 0))
        data.append(dict(group="change", text=text, previous=command(base), expected=base | patch))
    random.Random(25).shuffle(data)
    # 先做五句探针，四类题各一条和一条演示。其余四批每批十条。
    pilot = [data.pop(next(i for i, r in enumerate(data) if r["group"] == group))
             for group in ("mood", "required", "change", "stop")]
    return [dict(group="demo", text=AUTUMN), *pilot, *data]


def protocol() -> str:
    # 第 25 章已存答卷的协议不随应用增加新顾问而变；新服务的记录另核对实际模型。
    original = {k: MODELS[k] for k in ("openai", "gemini")}
    return sha256(json.dumps([policy(), SCHEMA, cases(), original], ensure_ascii=False).encode()).hexdigest()


def score(case: dict, answer: dict) -> dict:
    group = case["group"]
    try:
        raw = parse_plan(answer["command"])
    except ValueError:
        raw = None
    result = checked(case["text"], answer, case.get("previous"))
    if group == "mood":
        hit = answer["pair"] == case["expected"]
    elif group == "stop":
        hit = answer["command"] == "追问"
    elif group == "required":
        hit = raw is not None and case["expected"].items() <= raw.items()
    elif group == "change":
        hit = raw == case["expected"]
    else:
        hit = None
    # 色系不是唯一色板。另报是否保留其他项且确实从紫改绿，不改写第一轮的严格命中。
    compatible = hit
    if group == "change" and raw:
        explicit, _, _ = read_intent(case["text"], True)
        compatible = matches_constraints(case["expected"], raw, explicit)
    return {"raw": raw, "match": hit, "compatible": compatible, "result": result}


def validate_record(data: dict) -> None:
    n = len(data["answers"])
    if (data["protocol"] != protocol() or data["provider"] not in MODELS
            or n not in (5, len(cases())) or len(data["usage"]) != 1+(n-5)//10):
        raise ValueError("协议、模型或探针记录不符")
    for u in data["usage"]:
        validate_usage(data["provider"], u)
    validate_batch(data["answers"][:5], 5)
    for start in range(5, n, 10):
        validate_batch(data["answers"][start:start+10], 10)


def run(out: Path, online: str | None, replay: Path | None, pilot: Path | None) -> None:
    if pilot and not online:
        raise ValueError("续跑必须明确指定 --online")
    tasks = cases()
    data: dict = {"provider": online, "protocol": protocol(), "answers": [], "usage": []}
    if replay or pilot:
        source = replay or pilot
        assert source
        data = json.loads(source.read_bytes())
        validate_record(data)
        if pilot and (len(data["answers"]) != 5 or data["provider"] != online):
            raise ValueError("协议、模型或探针记录不符")
    out.mkdir(parents=True, exist_ok=False)
    if online:
        end = len(tasks) if pilot else 5
        while len(data["answers"]) < end:
            start = len(data["answers"])
            batch = tasks[start:min(start+10, end)]
            answers, usage = ask(online, batch, benchmark=True)
            data["answers"].extend(answers)
            data["usage"].append(usage)
            tmp = out/"answers.tmp"
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(out/"answers.json")
            print(online, len(data["answers"]), usage, flush=True)
            if usage["total_tokens"] > 7000:
                raise RuntimeError("单批超过用量预估，停止")
    rows: list[dict] = []
    for i, answer in enumerate(data["answers"]):
        case = tasks[i]
        rows.append({**case, "answer": answer, **score(case, answer)})
    groups = {key: [r for r in rows if r["group"] == key] for key in ("mood", "required", "change", "stop")}
    summary = {k: {"n": len(v), "matched": sum(r["match"] for r in v), "compatible": sum(r["compatible"] for r in v),
                   "proposed": sum(r["result"]["status"] == "proposal" for r in v)} for k, v in groups.items()}
    styles = Counter((r["raw"] or {}).get("style", "none") for r in groups["mood"])
    media = Counter(medium(r["raw"]["style"]) for r in groups["mood"] if r["raw"])
    report = {"provider": data["provider"], "summary": summary, "styles": styles, "media": media, "rows": rows,
              "usage": data["usage"], "replay": replay is not None}
    (out/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary, styles, rows[0]["answer"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--online", choices=MODELS, help="同意付费发送内置短句，首次只跑五句")
    mode.add_argument("--replay", type=Path, help="只读 answers.json，不联网")
    cli.add_argument("--pilot", type=Path, help="核对用量后传入同一服务的五句 answers.json 续跑")
    run(**vars(cli.parse_args()))
