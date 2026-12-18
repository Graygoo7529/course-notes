"""E2 开发集：显式 --online 才发送自拟语句；回放只重新评分，不冒充新请求。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from portrait_studio.language import (
    CHOICES, GRAMMAR, POLICY, QUESTIONS, Context, Query, agreed, checked_proposal,
    decision_text, decisions, local_first, rewrite, signature, validate,
)


CASES = Path(__file__).with_name("language_cases.json")
CHECK = Path(__file__).with_name("language_check.json")
CONTEXTS = {
    "new": Context(True, 0, 480),
    "empty": Context(False, 0, 480),
    "edit": Context(False, 80, 480, background_changed=True),
}


def _save(path: Path, data: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def obtain(queries: list[Query], out: Path, hashes: dict) -> dict:
    # 不把编号、分组、预期答案或任何作品字段传给提供方。
    fields, usage = decisions(queries)
    raw = {"hashes": hashes, "choices": fields, "decisions_usage": usage, "rewrites": []}
    _save(out / "answers.json", raw)
    for i, query in enumerate(queries, 1):
        text, usage = rewrite(query)
        raw["rewrites"].append({"text": text, "usage": usage})
        _save(out / "answers.json", raw)
        if i % 8 == 0:
            print(f"{i}/{len(queries)}", flush=True)
    return raw


def score(query: Query, gold: str | None, fields: dict, rewritten: str) -> dict:
    """按实际可执行的目标、操作、参数和眼部保护精确比较；区分追问、误拒与错改。"""
    expected = signature(validate(query, gold)) if gold is not None else None
    candidates = {}
    errors = {}
    for method, parse in (
        ("rules", lambda: validate(query, query.text)),
        ("decisions", lambda: checked_proposal(query, decision_text(query, fields))),
        ("slots", lambda: checked_proposal(query, decision_text(query, fields, require_gate=False))),
        ("llm", lambda: checked_proposal(query, rewritten)),
        ("gated", lambda: agreed(query, rewritten, fields, require_gate=True)),
        ("agreement", lambda: agreed(query, rewritten, fields)),
    ):
        try:
            candidates[method] = signature(parse())
        except ValueError as exc:
            candidates[method] = None
            errors[method] = str(exc)
    try:
        needs_model = local_first(query) is None
    except ValueError:
        needs_model = False
    for fallback in ("llm", "gated", "agreement"):
        candidates["rules+" + fallback] = candidates[fallback] if needs_model else candidates["rules"]
    outcomes = {}
    for method, actual in candidates.items():
        if actual is None:
            outcomes[method] = "clarified" if expected is None else "miss"
        else:
            outcomes[method] = "correct" if actual == expected else "wrong"
    return {"outcomes": outcomes, "errors": errors, "expected": expected,
            "needs_model": needs_model, "actual": candidates}


def evaluate(out: Path, replay: Path | None, *, check: bool = False) -> None:
    data = (CHECK if check else CASES).read_text(encoding="utf-8")
    cases = [(group, Query(text, CONTEXTS[mode], int(mode == "edit")), gold)
             for group, rows in json.loads(data).items() for mode, text, gold in rows]
    prompts = json.dumps([POLICY, GRAMMAR, CHOICES, QUESTIONS, [q.payload() for _, q, _ in cases]])
    hashes = {"cases": sha256(data.encode()).hexdigest(), "inputs": sha256(prompts.encode()).hexdigest()}
    for _, query, gold in cases:
        if gold is not None:
            validate(query, gold)
    out.mkdir(parents=True, exist_ok=False)
    if replay is None:
        raw = obtain([q for _, q, _ in cases], out, hashes)
    else:
        raw = json.loads(replay.read_text(encoding="utf-8"))
    if raw["hashes"] != hashes or len(raw["rewrites"]) != len(cases):
        raise ValueError("回放与本次样例或提示不符，或请求未完成")
    rows: list[dict] = []
    for (group, q, gold), fields, llm in zip(cases, raw["choices"], raw["rewrites"], strict=True):
        rows.append({"group": group, "text": q.text, **score(q, gold, fields, llm["text"])})
    summary = {}
    for method in rows[0]["outcomes"]:
        summary[method] = {label: sum(r["outcomes"][method] == label for r in rows)
                           for label in ("correct", "clarified", "miss", "wrong")}
        print(method, summary[method])
    _save(out / "scores.json", {"hashes": hashes, "replay": replay is not None, "summary": summary, "rows": rows})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--check", action="store_true", help="用另一组 24 条开发题检查改动")
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--online", action="store_true", help="调用付费 OpenAI API，仅传开发样例和抽象能力")
    source.add_argument("--replay", type=Path, help="仅从 answers.json 回放")
    args = cli.parse_args()
    evaluate(args.out, args.replay, check=args.check)
