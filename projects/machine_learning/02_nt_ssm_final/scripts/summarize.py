"""Validate the complete run matrix, then export compact reviewable E1/E2 tables."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

from scripts.experiment import candidates, write_json

METRICS = ("recall20", "ndcg20")
CONTRASTS = ("BA", "CB", "DC", "ED", "EA", "EC")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate(cfg: dict, selection: dict, runs: list[dict]) -> None:
    # Refuse incomplete, duplicate or mixed-protocol runs rather than averaging a subset.
    expected = {(g, s) for g in "ABCDE" for s in cfg["seeds"]}
    if len(runs) != len(expected) or {(r["group"], r["seed"]) for r in runs} != expected:
        raise ValueError("incomplete or duplicated confirmation matrix")
    chosen = {"A": None, "B": [1.] * 4}
    for group, grid in candidates(cfg).items():
        trials = [r for r in selection["trials"] if r["group"] == group]
        if [tuple(t["alpha"]) for t in trials] != grid or any(
            r["seed"] != cfg["screen_seed"] or r["epochs"] > cfg["screen_epochs"] for r in trials
        ):
            raise ValueError(f"wrong screening protocol: {group}")
        chosen[group] = max(trials, key=lambda r: r["valid_ndcg20"])["alpha"]
    if selection["selected"] != chosen:
        raise ValueError("selection differs from validation argmax")
    for r in runs:
        if r["alpha"] != chosen[r["group"]] or not 1 <= r["best_epoch"] <= r["epochs"] <= cfg["epochs"]:
            raise ValueError("confirmation does not match protocol")
        if not all(0 <= r["test_" + m] <= 1 for m in METRICS):
            raise ValueError("invalid ranking metric")


def aggregate(name: str, runs: list[dict]) -> tuple[list[dict], list[dict]]:
    by_trial = {(r["group"], r["seed"]): r for r in runs}
    seeds = sorted({r["seed"] for r in runs})
    summary, differences = [], []
    for group in "ABCDE":
        rows = [by_trial[group, s] for s in seeds]
        record = {"dataset": name, "group": group, "n": len(seeds)}
        for metric in METRICS:
            values = [r["test_" + metric] for r in rows]
            record[metric] = mean(values)
            record[metric + "_sd"] = stdev(values)
        record["mean_seconds"] = mean(r["seconds"] for r in rows)
        record["max_peak_mib"] = max(r["peak_mib"] for r in rows)
        summary.append(record)
    for left, right in CONTRASTS:
        for s in seeds:
            row = {"dataset": name, "contrast": f"{left}-{right}", "seed": s}
            for metric in METRICS:
                key = "test_" + metric
                row[metric] = by_trial[left, s][key] - by_trial[right, s][key]
            differences.append(row)
    return summary, differences


def summarize(root: Path, dest: Path) -> None:
    manifest = load_json(root / "manifest.json")
    cfg = manifest["config"]
    tables = {k: [] for k in ["counts", "screen", "confirm", "summary", "paired", "curves"]}
    for name in cfg["datasets"]:
        directory = root / name
        results = load_json(directory / "results.json")
        selection = load_json(directory / "selection.json")
        validate(cfg, selection, results["runs"])
        tables["counts"].append({"dataset": name, **results["stats"]})
        for t in selection["trials"]:
            selected = t["alpha"] == selection["selected"][t["group"]]
            tables["screen"].append({"dataset": name, **t, "selected": selected})
        for run in results["runs"]:
            tables["confirm"].append({"dataset": name, **run})
            key = {k: run[k] for k in ("group", "seed")}
            curve = directory / f"confirm/{run['seed']}/{run['group']}/curve.csv"
            with curve.open(newline="") as f:
                points = list(csv.DictReader(f))
            best = max(points, key=lambda p: float(p["valid_ndcg20"]))
            if (len(points) != run["epochs"] or int(best["epoch"]) != run["best_epoch"]
                    or not math.isclose(float(best["valid_ndcg20"]), run["valid_ndcg20"])):
                raise ValueError(f"best checkpoint does not match curve: {curve}")
            for p in points:
                tables["curves"].append({
                    "dataset": name, **key, "epoch": p["epoch"], "loss": f"{float(p['loss']):.7f}",
                    "valid_recall20": f"{float(p['valid_recall20']):.8f}",
                    "valid_ndcg20": f"{float(p['valid_ndcg20']):.8f}",
                    "train_s": f"{float(p['train_s']):.5f}", "eval_s": f"{float(p['eval_s']):.5f}",
                })
        summary, differences = aggregate(name, results["runs"])
        tables["summary"].extend(summary)
        tables["paired"].extend(differences)
        for r in summary:
            print(f"{name} {r['group']} Recall@20={r['recall20']:.5f} +/- {r['recall20_sd']:.5f}"
                  f" NDCG@20={r['ndcg20']:.5f} +/- {r['ndcg20_sd']:.5f}")
    dest.mkdir(parents=True, exist_ok=True)
    write_json(dest / "manifest.json", manifest)
    for table, rows in tables.items():
        write_csv(dest / f"{table}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/main"))
    parser.add_argument("--dest", type=Path, default=Path("results"))
    args = parser.parse_args()
    summarize(args.root, args.dest)
