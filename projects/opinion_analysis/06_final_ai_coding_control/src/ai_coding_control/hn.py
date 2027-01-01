"""Fetch the frozen HN sample. Firebase supplies adjacency; Algolia is a coverage check."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path
from typing import Any

import httpx

CACHE = Path("data/hn.sqlite")
SAMPLE = Path("docs/样本清单.csv")


@dataclass(frozen=True)
class Stratum:
    sample: str
    period: str
    topic: str
    candidates: int | None


def load_sample(path: Path = SAMPLE) -> dict[int, Stratum]:
    stories = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            group = Stratum(row["sample"], row["period"], row["topic"],
                            int(row["candidates"]) if row["candidates"] else None)
            for story_id in map(int, row["story_ids"].split()):
                if story_id in stories:
                    raise ValueError(f"Duplicate story {story_id}")
                stories[story_id] = group
    return stories


def get_json(client: httpx.Client, url: str, item_id: int | None = None) -> dict[str, Any]:
    for attempt in range(4):
        try:
            response = client.get(url)
            response.raise_for_status()
            data = response.json()
            if not data or (item_id is not None and data.get("id") != item_id):
                raise ValueError(f"Missing or mismatched item {item_id}")
            return data
        except (httpx.HTTPError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


def fetch(client: httpx.Client, source: str, item_id: int) -> str:
    if source == "official":
        item = get_json(client, f"https://hacker-news.firebaseio.com/v0/item/{item_id}.json", item_id)
        if item.get("deleted") or item.get("dead"):
            # Keep the structural placeholder, not the hidden text or identity.
            item.pop("text", None)
            item.pop("by", None)
        return json.dumps(item, ensure_ascii=False)

    if source == "flat":
        url = (f"https://hn.algolia.com/api/v1/search_by_date?tags=comment,story_{item_id}"
               "&hitsPerPage=500&attributesToRetrieve=objectID,story_id&attributesToHighlight=[]")
        ids = set()
        page = 0
        while True:
            result = get_json(client, f"{url}&page={page}")
            for hit in result["hits"]:
                if int(hit["story_id"]) != item_id:
                    raise ValueError(f"Unexpected story in flat index for {item_id}")
                ids.add(int(hit["objectID"]))
            page += 1
            if page >= result["nbPages"]:
                return json.dumps(sorted(ids))

    root = get_json(client, f"https://hn.algolia.com/api/v1/items/{item_id}", item_id)
    pending = list(root["children"])
    visible = set()
    while pending:
        node = pending.pop()
        pending.extend(node.get("children") or [])
        if node.get("author") and node.get("text") and not (node.get("dead") or node.get("deleted")):
            visible.add(node["id"])
    return json.dumps(sorted(visible))


def collect(db: sqlite3.Connection, client: httpx.Client, roots: set[int], workers: int) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS cache (
        source TEXT, id INTEGER, fetched_at TEXT, body TEXT, PRIMARY KEY (source, id)
    )""")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for source in ("algolia", "flat", "official"):
            known = {i for (i,) in db.execute("SELECT id FROM cache WHERE source=?", (source,))}
            frontier = set(roots)
            if source == "official":
                # A comment may point to a parent whose kids list omits it.
                for sid, body in db.execute("SELECT id, body FROM cache WHERE source='flat'"):
                    if sid in roots:
                        frontier.update(json.loads(body))
            seen: set[int] = set()
            while frontier:
                for batch in batched(sorted(frontier - known), 100):
                    results = pool.map(lambda i: fetch(client, source, i), batch)
                    with db:
                        db.executemany(
                            "INSERT INTO cache VALUES (?,?,?,?)",
                            ((source, i, datetime.now(UTC).isoformat(), body)
                             for i, body in zip(batch, results, strict=True)),
                        )
                seen.update(frontier)
                if source != "official":
                    break
                children = set()
                for i in frontier:
                    (body,) = db.execute("SELECT body FROM cache WHERE source=? AND id=?", (source, i)).fetchone()
                    item = json.loads(body)
                    children.update(item.get("kids", []))
                    if item.get("parent"):
                        children.add(item["parent"])
                frontier = children - seen
                print(f"official: {len(seen)} cached, {len(frontier)} next", flush=True)
            print(f"{source}: {len(seen)} items complete", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=10)
    args = parser.parse_args()
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(args.cache)) as db, httpx.Client(timeout=20) as client:
        collect(db, client, set(load_sample()), args.workers)


if __name__ == "__main__":
    main()
