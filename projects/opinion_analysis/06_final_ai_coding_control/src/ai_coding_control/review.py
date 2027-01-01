"""Draw disjoint development and blind review samples. Never write into a reviewer's answers."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd

from .corpus import DATA, Row

# Comments already used in the plan, pilot demonstration or framing examples.
EXAMPLES = {
    43449120, 43449161, 43484345, 43815735, 43815898, 43816080, 43990279, 43990709,
    43990835, 44549961, 44551579, 45550603, 45551297, 45551742, 46704088, 47250915,
    48003528, 48003691, 48004014, 48347969, 48770560, 48770951, 48773203, 49036121,
    49498684, 49499481, 49499952, 50765295, 50770139, 50770282, 50772499,
}


def draw(comments: dict[int, Row], replies: list[Row], seed: int) -> tuple[list[Row], list[Row], list[Row]]:
    rng = random.Random(seed)
    cells: dict[tuple[str, str], list[int]] = defaultdict(list)
    paths: dict[tuple[str, str], list[tuple[int, ...]]] = defaultdict(list)
    for cid, c in comments.items():
        if c["sample"] == "main":
            cells[c["period"], c["topic"]].append(cid)
    for edge in replies:
        if edge["sample"] == "main" and not pd.isna(edge["a2"]):
            paths[edge["period"], edge["topic"]].append((edge["a1"], edge["b"], int(edge["a2"])))

    used = set(EXAMPLES)
    development, key, tasks = [], [], []
    for index, cell in enumerate(sorted(cells)):
        # Alternate the extra six examples, so each topic supplies ten open readings.
        n_open = 2 + index % 2
        pool = sorted(paths[cell])
        rng.shuffle(pool)
        selected = []
        for ids in pool:
            if not used.intersection(ids):
                selected.append(ids)
                used.update(ids)
            if len(selected) == n_open + 5:
                break
        if len(selected) < n_open + 5:
            raise ValueError(f"Insufficient independent turns in {cell}")
        for a1, b, a2 in selected[:n_open]:
            development.append(dict(ids=[a1, b, a2], texts=[comments[i]["text"] for i in (a1, b, a2)]))
        for a1, b, a2 in selected[n_open:]:
            for kind, left, right in (("reply", a1, b), ("change", a1, a2)):
                key.append(dict(kind=kind, left=left, right=right, b=b))

        candidates = sorted(cells[cell])
        rng.shuffle(candidates)
        count = 0
        for cid in candidates:
            parent = comments[cid]["parent_id"]
            if cid in used or parent in used:
                continue
            context = parent if parent in comments else None
            used.add(cid)
            if context:
                used.add(context)
            key.append(dict(kind="comment", left=context, right=cid))
            count += 1
            if count == 10:
                break
        if count != 10:
            raise ValueError(f"Insufficient independent comments in {cell}")

    rng.shuffle(development)
    rng.shuffle(key)
    key.sort(key=lambda r: ("comment", "reply", "change").index(r["kind"]))
    for i, r in enumerate(key, 1):
        r["qid"] = f"Q{i:03d}"
        tasks.append(dict(qid=r["qid"], kind=r["kind"], left=comments.get(r["left"], {}).get("text", ""),
                          right=comments[r["right"]]["text"]))
    return development, key, tasks


def render(tasks: list[Row]) -> str:
    payload = json.dumps(tasks, ensure_ascii=False)
    version = hashlib.sha256(payload.encode()).hexdigest()[:16]
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    return template.replace("__VERSION__", version).replace("__TASKS__", payload.replace("<", r"\u003c"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=Path("outputs/review"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    comments = pd.read_parquet(args.data / "comments.parquet").set_index("comment_id").to_dict("index")
    replies = pd.read_parquet(args.data / "replies.parquet").to_dict("records")
    development, key, tasks = draw(comments, replies, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("development", development), ("key", key)):
        (args.output / f"{name}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (args.output / "review.html").write_text(render(tasks), encoding="utf-8")
    print(f"{len(development)} development dialogues; {len(tasks)} blind screens -> {args.output}")


if __name__ == "__main__":
    main()
