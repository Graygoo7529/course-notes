"""Build the local corpus and reconcile the official HN tree against the pilot index."""

from __future__ import annotations

import argparse
import html
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd

from .hn import CACHE, Stratum, load_sample

DATA = Path("data/hn")
OUTPUT = Path("outputs/hn")
Row = dict[str, Any]
DEBTS = {
    "technical": re.compile(r"\btechnical[\s–-]+debts?\b", re.I),
    "cognitive": re.compile(r"\b(?:cognitive|comprehension)[\s–-]+debts?\b", re.I),
    "intent": re.compile(r"\bintent[\s–-]+debts?\b", re.I),
}


def plain_text(raw: str) -> str:
    # Strip actual markup before decoding literal code such as &lt;T&gt; and quoted '>'.
    paragraphs = re.sub(r"<(?:p|br|/?pre)\b[^>]*>", "\n", raw, flags=re.I)
    return html.unescape(re.sub(r"<[^>]+>", "", paragraphs)).strip()


def load_cache(path: Path) -> tuple[dict[int, Row], dict[int, set[int]], dict[int, set[int]], dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError("Run python -m ai_coding_control.hn first")
    items, pilot, flat = {}, {}, {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        for source, key, body in db.execute("SELECT source, id, body FROM cache"):
            if source == "official":
                items[key] = json.loads(body)
            elif source == "algolia":
                pilot[key] = set(json.loads(body))
            elif source == "flat":
                flat[key] = set(json.loads(body))
        first, last = db.execute("SELECT min(fetched_at), max(fetched_at) FROM cache").fetchone()
    return items, pilot, flat, {"first_fetch": first, "last_fetch": last}


def thread(story_id: int, group: Stratum, items: dict[int, Row], pilot: set[int],
           accounts: dict[str, str], flat: set[int]) -> tuple[Row, list[Row], list[Row], list[Row]]:
    """Keep readable descendants of hidden comments, never reconnect across a missing parent."""
    root = items[story_id]
    date = datetime.fromtimestamp(root["time"], UTC)
    if root["type"] != "story" or f"{date.year}H{1 if date.month <= 6 else 2}" != group.period:
        raise ValueError(f"Wrong story or sampling period for {story_id}")
    keys = dict(story_id=story_id, sample=group.sample, period=group.period, topic=group.topic)
    comments: dict[int, Row] = {}
    audit: list[Row] = []
    seen = {story_id}
    hidden: Counter[str] = Counter()
    extra: dict[int, list[int]] = defaultdict(list)
    for cid in sorted(flat):
        pid = items[cid]["parent"]
        if cid not in items[pid].get("kids", []):
            extra[pid].append(cid)
    stack = [(story_id, 0)]
    while stack:
        parent, depth = stack.pop()
        for cid in items[parent].get("kids", []) + extra.get(parent, []):
            if cid in seen:
                raise ValueError(f"Repeated child or cycle: {cid}")
            seen.add(cid)
            node = items[cid]
            if node["type"] != "comment" or node["parent"] != parent:
                raise ValueError(f"Broken official parent link {parent} -> {cid}")
            stack.append((cid, depth + 1))
            text = plain_text(node.get("text") or "")
            if node.get("deleted"):
                status = "deleted"
            elif node.get("dead"):
                status = "dead"
            elif not node.get("by") or not text:
                status = "empty"
            else:
                status = "visible"
            parent_only = cid in extra.get(parent, [])
            if status != "visible" or cid not in pilot or parent_only:
                audit.append(dict(**keys, comment_id=cid, parent_id=parent, status=status,
                                  in_pilot=cid in pilot, in_flat=cid in flat, parent_only=parent_only))
            if status != "visible":
                hidden[status] += 1
                continue
            author = accounts.setdefault(node["by"], f"U{len(accounts) + 1:05d}")
            comments[cid] = dict(
                **keys, comment_id=cid, parent_id=parent, account=author, depth=depth + 1,
                time=node["time"], text=text, in_pilot=cid in pilot,
                **{name: bool(pattern.search(text)) for name, pattern in DEBTS.items()},
            )
    if flat - seen:
        raise ValueError(f"Cannot confirm the root of {flat - seen} in {story_id}")
    for cid in sorted(pilot - seen):
        audit.append(dict(**keys, comment_id=cid, parent_id=None, status="index_only", in_pilot=True))

    relations: Counter[str] = Counter()
    answers: dict[tuple[int, str], list[int]] = defaultdict(list)
    for cid, row in comments.items():
        parent = row["parent_id"]
        if parent == story_id:
            relation = "top"
        elif parent not in comments:
            relation = "orphan"
        elif row["time"] < comments[parent]["time"]:
            raise ValueError(f"Reply {cid} predates {parent}")
        elif row["account"] == comments[parent]["account"]:
            relation = "self"
        else:
            relation = "other"
            answers[parent, row["account"]].append(cid)
        row["relation"] = relation
        relations[relation] += 1

    replies: list[Row] = []
    for b, row in comments.items():
        if row["relation"] != "other":
            continue
        a1 = row["parent_id"]
        matches = answers.get((b, comments[a1]["account"]), [])
        first = min(matches, key=lambda cid: (comments[cid]["time"], cid), default=None)
        replies.append(dict(**keys, a1=a1, b=b, a2=first, answers=len(matches)))

    story = dict(
        **keys, candidates=group.candidates, title=root["title"], url=root.get("url"), time=root["time"],
        listed=root["descendants"], visited=len(seen) - 1, visible=len(comments),
        deleted=hidden["deleted"], dead=hidden["dead"], empty=hidden["empty"],
        pilot=len(pilot), flat=len(flat), parent_only=sum(map(len, extra.values())),
        recovered=len(comments.keys() - pilot), pilot_only=len(pilot - comments.keys()),
        gap=root["descendants"] - len(comments), top=relations["top"], orphan=relations["orphan"],
        self_reply=relations["self"], pairs=len(replies), paths=sum(r["answers"] for r in replies),
        returns=sum(r["a2"] is not None for r in replies),
    )
    return story, list(comments.values()), replies, audit


def summary(stories: list[Row], comments: list[Row], replies: list[Row]) -> Row:
    ids = {s["story_id"] for s in stories}
    rows = [r for r in comments if r["story_id"] in ids]
    subjects: dict[tuple[str, str], set[str]] = defaultdict(set)
    yearly: dict[str, Counter[str]] = defaultdict(Counter)
    activity: dict[tuple[str, str], set[int]] = defaultdict(set)
    for r in rows:
        account, year = r["account"], r["period"][:4]
        yearly[year][account] += 1
        activity[account, year].add(r["story_id"])
        subjects[account, year].add(r["topic"])
    shared = yearly.get("2025", Counter()) & yearly.get("2026", Counter())
    returned = [r for r in replies if r["story_id"] in ids and r["a2"] is not None]
    by_id = {r["comment_id"]: r for r in rows}
    partners: dict[int, set[str]] = defaultdict(set)
    for r in returned:
        partners[r["a1"]].add(by_id[r["b"]]["account"])
    multi = [r for r in returned if len(partners[r["a1"]]) >= 2]
    totals = {k: sum(s[k] for s in stories) for k in (
        "listed", "visited", "deleted", "dead", "empty", "visible", "pilot", "flat", "parent_only", "recovered",
        "pilot_only", "gap", "top", "orphan", "self_reply", "pairs", "paths", "returns",
    )}
    return dict(
        stories=len(ids), **totals, accounts=len({r["account"] for r in rows}),
        openers=len(partners), return_threads=len({r["story_id"] for r in returned}),
        multi_openers=len({r["a1"] for r in multi}), multi_returns=len(multi),
        multi_threads=len({r["story_id"] for r in multi}),
        cross_year=len(shared), twice_each_year=sum(count >= 2 for count in shared.values()),
        two_threads_each_year=sum(min(len(activity[a, y]) for y in yearly) >= 2 for a in shared),
        same_topic=sum(bool(subjects[a, "2025"] & subjects[a, "2026"]) for a in shared),
        years={y: dict(accounts=len(counts), comments=counts.total(),
                       returning_comments=sum(counts[a] for a in shared)) for y, counts in yearly.items()},
        **{term: sum(r[term] for r in rows) for term in DEBTS},
    )


def term_rates(stories: list[Row], comments: list[Row]) -> list[Row]:
    """Exercise the planned weights on literal mentions, not inferred positions."""
    hits: dict[int, Counter[str]] = defaultdict(Counter)
    for r in comments:
        hits[r["story_id"]].update(name for name in DEBTS if r[name])
    results = []
    for period in sorted({s["period"] for s in stories}):
        block = [s for s in stories if s["period"] == period]
        population = {s["topic"]: s["candidates"] for s in block}
        for term in DEBTS:
            rates: dict[str, list[float]] = defaultdict(list)
            for s in block:
                if s["visible"]:
                    rates[s["topic"]].append(hits[s["story_id"]][term] / s["visible"])
            if rates.keys() != population.keys():
                raise ValueError(f"Empty title stratum in {period}")
            topic_rates = {k: mean(v) for k, v in rates.items()}
            counts = {s["story_id"]: hits[s["story_id"]][term] for s in block}
            largest = max(counts.values())
            results.append(dict(
                period=period, term=term, mentions=sum(counts.values()),
                visible=sum(s["visible"] for s in block), threads=sum(n > 0 for n in counts.values()),
                peak_count=largest, peak_threads=" ".join(str(i) for i, n in counts.items() if n == largest and n),
                fixed=mean(topic_rates.values()),
                mix=sum(population[k] * v for k, v in topic_rates.items()) / sum(population.values()),
            ))
    return results


def build(cache: Path, data: Path, output: Path) -> None:
    items, pilot, flat, meta = load_cache(cache)
    stories, comments, replies, audit = [], [], [], []
    accounts: dict[str, str] = {}
    for sid, group in load_sample().items():
        try:
            s, cs, rs, diff = thread(sid, group, items, pilot[sid], accounts, flat[sid])
        except KeyError as error:
            raise ValueError(f"Incomplete snapshot for {sid}: {error}; resume ai_coding_control.hn") from error
        stories.append(s)
        comments.extend(cs)
        replies.extend(rs)
        audit.extend(diff)
    if len({r["comment_id"] for r in comments}) != len(comments):
        raise ValueError("Comment appears in multiple stories")

    main = [s for s in stories if s["sample"] == "main"]
    largest = max(main, key=lambda s: s["recovered"])["story_id"]
    groups = {
        "main": main,
        "case": [s for s in stories if s["sample"] == "case"],
        f"without_{largest}": [s for s in main if s["story_id"] != largest],
        **{p: [s for s in main if s["period"] == p] for p in sorted({s["period"] for s in main})},
    }
    results = {name: summary(group, comments, replies) for name, group in groups.items()}
    data.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    for name, records in (("stories", stories), ("comments", comments), ("replies", replies)):
        frame = pd.DataFrame(records)
        if name == "replies":
            frame["a2"] = frame["a2"].astype("Int64")
        frame.to_parquet(data / f"{name}.parquet", index=False)
    pd.DataFrame(stories).to_csv(output / "threads.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(audit).to_csv(output / "coverage.csv", index=False)
    pd.DataFrame(term_rates(main, comments)).to_csv(output / "term_rates.csv", index=False)
    (output / "summary.json").write_text(json.dumps({**meta, **results}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results["main"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.cache, args.data, args.output)


if __name__ == "__main__":
    main()
