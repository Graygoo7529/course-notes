"""Follow-up coding without overwriting the frozen 60-thread experiment."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing, nullcontext
from pathlib import Path

import httpx
import pandas as pd

from .corpus import DATA, load_cache, thread
from .hn import CACHE, Stratum, collect, load_sample
from .inference import check_evidence, headers, run
from .results import TABLES
from .semantic import PRIMARY, SECOND, Item, check_controls, comment_items, controls, observations, retask

EXTRA = Path("data/agent_supplement.sqlite")
OUT = Path("outputs/supplement")
PERIOD = "2026H2"


def genres() -> pd.Series:
    frame = pd.read_csv("docs/末期智能体标题分组.csv").set_index("story_id", verify_integrity=True)
    base = load_sample()
    original = {sid for sid, g in base.items() if g.period == PERIOD and g.topic == "agent"}
    if (set(frame.index) & set(base) != original or set(frame.genre) != {"product", "other"}
            or {base[sid].candidates for sid in original} != {len(frame)}):
        raise ValueError("Supplement disagrees with the frozen sampling frame")
    return frame.genre


def prepare(fetch: bool, workers: int) -> None:
    grouping = genres()
    ids = set(grouping.index) - set(load_sample())
    if fetch:
        with closing(sqlite3.connect(EXTRA)) as db, httpx.Client(timeout=20) as client:
            collect(db, client, ids, workers)
    items, nested, flat, dates = load_cache(EXTRA)
    # Reuse the original aliases. Independent alias counters would create false shared users.
    original, _, _, _ = load_cache(CACHE)
    base = pd.read_parquet(DATA / "comments.parquet").set_index("comment_id")
    accounts = {original[cid]["by"]: user for cid, user in base.account.items()}
    if len(accounts) != base.account.nunique() or len(set(accounts.values())) != len(accounts):
        raise ValueError("Base account mapping does not match the snapshot")
    group = Stratum("supplement", PERIOD, "agent", len(grouping))
    stories, comments = [], []
    for sid in sorted(ids):
        story, rows, _, _ = thread(sid, group, items, nested[sid], accounts, flat[sid])
        if story["gap"]:
            raise ValueError(f"Unresolved coverage gap for {sid}")
        stories.append(story)
        comments.extend(rows)
    frame = pd.DataFrame(comments)
    if frame.comment_id.duplicated().any() or frame.comment_id.isin(base.index).any():
        raise ValueError("Repeated comment in supplement")
    OUT.mkdir(exist_ok=True, parents=True)
    frame.to_parquet(OUT / "comments.parquet", index=False)
    pd.DataFrame(stories).to_parquet(OUT / "stories.parquet", index=False)
    print(len(stories), "additional threads;", len(frame), "readable comments;", dates)


def reserve_items() -> list[Item]:
    # Do not select on the original change labels, even on perceived comparability.
    coded = pd.read_parquet(TABLES / "coded.parquet")
    claims = coded.index[coded.fast & coded.authority.eq("na")]
    replies = pd.read_parquet(DATA / "replies.parquet").dropna(subset=["a2"])
    keys = set(replies.loc[replies.a1.isin(claims), "b"])
    pairs = [Item("reserve", x.key, x.story, x.left, x.right) for x in observations()
             if x.kind == "change" and x.key in keys]
    if not pairs or {x.key for x in pairs} != keys:
        raise ValueError("Missing return views")
    return pairs


def check_reserve(client: httpx.Client | None) -> None:
    gain = "Our team ships twice as fast with AI."
    cases = [
        (gain, "But I personally review every patch before it goes out."),
        (gain, "A second model checks all code automatically."),
        (gain + " I inspect all changes.", "As I said, I inspect each change."),
        ("AI is exciting.", "I read every diff."),
        (gain, "On an unrelated project I decide the design."),
    ]
    tests = [Item("reserve", i, i, a, b) for i, (a, b) in enumerate(cases)]
    gate, _ = run(client, tests, SECOND, 1, 8)
    if {r["key"] for r in gate if r["supported"]} != {0}:
        raise ValueError("Failed human oversight controls")


def code(kind: str, online: bool, workers: int) -> None:
    if kind == "reserve":
        items = reserve_items()
        model, size = SECOND, 8
    else:
        items = retask(comment_items(pd.read_parquet(OUT / "comments.parquet").to_dict("records")), kind)
        model, size = (PRIMARY, 16) if kind == "comment" else (SECOND, 20)
    with (httpx.Client(headers=headers(), timeout=100) if online else nullcontext(None)) as client:
        if kind == "comment":
            gate, _ = run(client, controls(), model, workers, size)
            check_controls(gate)
        elif kind == "reserve":
            check_reserve(client)
        else:
            gate, _ = run(client, retask(controls(), kind), model, workers, size)
            check_evidence(gate)
        rows, usage = run(client, items, model, workers, size)
    labels = pd.DataFrame(rows).set_index("key", verify_integrity=True)
    if set(labels.index) != {item.key for item in items}:
        raise ValueError("Incomplete supplemental labels")
    OUT.mkdir(exist_ok=True, parents=True)
    labels.to_parquet(OUT / f"{kind}.parquet")
    meta = dict(model=model, size=size, **usage)
    (OUT / f"{kind}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(kind, len(rows), meta)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "comment", "evidence", "reserve"))
    parser.add_argument("--online", action="store_true", help="prepare: fetch HN; other stages: allow paid ZHIZZ calls")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=6)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.online, args.workers)
    else:
        code(args.stage, args.online, args.workers)


if __name__ == "__main__":
    main()
