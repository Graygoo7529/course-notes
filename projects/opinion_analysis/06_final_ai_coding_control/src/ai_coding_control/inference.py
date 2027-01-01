"""Content-addressed inference on masked public comments. Offline unless --online is given."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path

import httpx
import pandas as pd
from dotenv import dotenv_values

from .corpus import Row
from .semantic import (OUT, PRIMARY, SECOND, Item, batches, check_controls, controls,
                       observations, parse, request, retask)

BASE = "https://api.zhizengzeng.com/v1"
CACHE = Path("data/semantic")
MODELS = (PRIMARY, "gpt-6-luna", SECOND)


def headers() -> dict[str, str]:
    key = dotenv_values("data/.env", encoding="utf-8-sig", interpolate=False).get("ZHIZZ", "")
    if not key or not key.isascii() or not key.isprintable() or any(c.isspace() for c in key):
        raise ValueError("Configure ZHIZZ in the local, ignored data/.env")
    return {"Authorization": f"Bearer {key}"}


def cached(client: httpx.Client | None, route: str, payload: Row, cache: Path) -> tuple[Row, str]:
    url = BASE + route
    serialized = json.dumps([url, payload], ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(serialized.encode()).hexdigest()
    path = cache / f"{digest}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8")), digest
    if client is None:
        raise FileNotFoundError(f"Missing {digest[:12]}; --online required to spend API credits")
    for attempt in range(4):
        try:
            response = client.post(url, json=payload)
            if response.status_code not in (408, 429, 500, 502, 503, 504):
                response.raise_for_status()
                break
            if attempt == 3:
                response.raise_for_status()
        except httpx.TransportError:
            if attempt == 3:
                raise
        time.sleep(2**attempt)
    body = response.json()
    if body.get("model") != payload["model"]:
        raise ValueError("Response model mismatch; abort without mixing model versions")
    result = {k: body[k] for k in ("model", "usage", "choices", "answers") if k in body}
    result["fetched"] = datetime.now(UTC).isoformat()
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)
    return result, digest


def infer(batch: list[Item], model: str, client: httpx.Client | None, cache: Path) -> tuple[list[Row], Counter]:
    payload = request(batch, model)
    body, digest = cached(client, "/chat/completions", payload, cache)
    usage = body.get("usage", {})
    cost = Counter(calls=1, input=usage.get("prompt_tokens", 0), output=usage.get("completion_tokens", 0))
    try:
        results = parse(batch, body)
    except (ValueError, TypeError, KeyError, IndexError) as error:
        # Cache rejected batches too: recursion must be reproducible without paying twice.
        if len(batch) == 1:
            raise ValueError(f"Invalid single answer {batch[0].key}, cache {digest}") from error
        cost["split"] += 1
        results = []
        mid = len(batch) // 2
        for part in (batch[:mid], batch[mid:]):
            rows, partial = infer(part, model, client, cache)
            results.extend(rows)
            cost.update(partial)
        return results, cost
    return [
        dict(key=x.key, kind=x.kind, model=model, batch=digest, **result)
        for x, result in zip(batch, results, strict=True)
    ], cost


def run(client: httpx.Client | None, items: list[Item], model: str, workers: int,
        size: int, limit: int | None = None) -> tuple[list[Row], dict]:
    jobs = batches(items, size)[:limit]
    rows = []
    cost = Counter()
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        for chunk in batched(jobs, 2 * workers):
            for output, usage in pool.map(lambda batch: infer(batch, model, client, CACHE), chunk):
                rows.extend(output)
                cost.update(usage)
            if client is not None:
                print(f"{model}: {len(rows)}/{len(items)} observations, {dict(cost)}", flush=True)
    return rows, dict(cost)


def blind(items: list[Item]) -> list[Item]:
    key = json.loads(Path("outputs/review/key.json").read_text(encoding="utf-8"))
    ids = {("change", r["b"]) if r["kind"] == "change" else ("comment", r["right"]) for r in key}
    selected = [x for x in items if (x.kind, x.key) in ids]
    if len(selected) != len(key) or len(key) != 240:
        raise ValueError("Blind key does not match this corpus")
    return selected


def check_evidence(gate: list[Row]) -> None:
    if ({r["key"] for r in gate if r["C"]} != {1} or {r["key"] for r in gate if r["P"]} != {1}
            or {r["key"] for r in gate if r["T"]} != {4}):
        raise ValueError("Failed evidence controls")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("gate", "blind", "all", "evidence", "speed"))
    parser.add_argument("--online", action="store_true", help="allow paid requests via ZHIZZ")
    parser.add_argument("--model", choices=MODELS, default=PRIMARY)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=6)
    parser.add_argument("--size", type=int, choices=range(1, 25), default=16)
    parser.add_argument("--limit", type=int, help="pilot: first N batches only")
    args = parser.parse_args()
    model = args.model
    client = httpx.Client(headers=headers(), timeout=100) if args.online else None
    try:
        if args.stage == "speed":
            gate, usage = run(client, retask(controls(), "speed"), model, args.workers, args.size)
            if {r["key"] for r in gate if r["policy"] == "human"} != {3}:
                raise ValueError("Failed productivity check")
        elif args.stage == "evidence":
            gate, usage = run(client, retask(controls(), "evidence"), model, args.workers, args.size)
            check_evidence(gate)
        else:
            gate, usage = run(client, controls(), model, args.workers, args.size)
            check_controls(gate)
        print(f"{len(gate)} synthetic checks passed", usage)
        if args.stage == "gate":
            return
        items = observations()
        if args.stage == "blind":
            items = blind(items)
        elif args.stage in ("evidence", "speed"):
            main_ids = set(pd.read_parquet("data/hn/stories.parquet").query("sample == 'main'").story_id)
            items = [i for i in retask(items, args.stage) if i.story in main_ids]
            if args.stage == "speed":
                labels = pd.read_parquet(OUT / f"all-{PRIMARY}.parquet")
                positive = set(labels.loc[labels.speed == "fast", "key"])
                items = [i for i in items if i.key in positive]
        rows, usage = run(client, items, model, args.workers, args.size, args.limit)
    finally:
        if client is not None:
            client.close()
    frame = pd.DataFrame(rows)
    if args.stage == "speed":
        print(frame.policy.value_counts(), usage)
    elif args.stage == "evidence":
        print(frame[["T", "C", "P"]].sum(), usage)
    else:
        print(frame.groupby(["kind", "scope"]).size(), usage)
    if args.limit is None:
        if len(rows) != len(items) or frame.duplicated(["kind", "key"]).any():
            raise ValueError("Incomplete or duplicate labels")
        OUT.mkdir(parents=True, exist_ok=True)
        stem = OUT / f"{args.stage}-{model}"
        frame.to_parquet(f"{stem}.parquet", index=False)
        Path(f"{stem}.json").write_text(json.dumps(dict(model=model, size=args.size, **usage), indent=2))


if __name__ == "__main__":
    main()
