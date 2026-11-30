"""应用有原行锚点的定向核读决策；重切所有建图记录，不修改首轮。"""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import pandas as pd

from .audit import PROJECT, workbook_hash
from .events import build_graph
from .posts import ENTITY


def unknown_sample(posts: pd.DataFrame, seed: int):
    unknown = posts.loc[posts["reason"].eq("insufficient_body_evidence") & posts["time"].notna()]
    bodies = unknown.sort_values(["time", "excel_row"]).drop_duplicates("body").copy()
    bodies["week"] = (bodies["time"].dt.normalize() - posts["time"].min().normalize()).dt.days // 7 + 1
    bodies["long"] = bodies["body_chars"].ge(15)
    bodies["entity"] = bodies["body"].str.contains(ENTITY)
    strata = ["week", "long", "entity"]
    sample = bodies.sample(frac=1, random_state=seed).groupby(strata).head(3)
    return sample.sort_values(strata + ["excel_row"]), bodies.groupby(strata).size()


def repeat_evidence(folder: Path, edges: pd.DataFrame) -> pd.DataFrame:
    keys = edges.loc[edges["in_repeat_graph"], ["u", "v"]]
    return pd.read_parquet(folder / "edge_evidence.parquet").merge(
        keys, on=["u", "v"], validate="many_to_one")


def validate_decisions(decisions: pd.DataFrame, rows: pd.DataFrame, scope: set):
    if decisions["exact_template"].duplicated().any() or set(decisions["exact_template"]) != scope:
        raise ValueError("核读清单必须恰好覆盖两个窗口原重复边涉及的全部精确模板。")
    by_row = rows.set_index("excel_row")["template"]
    if not decisions["anchor_row"].map(by_row).eq(decisions["exact_template"]).all():
        raise ValueError("核读锚点与精确模板不符。")
    mapping = decisions.set_index("exact_template")["family"].to_dict()
    families = set(mapping.values())
    if any(mapping.get(f) != f for f in families):
        raise ValueError("每个归并组必须直指清单中的固定代表，不接受链式归并。")
    uncertain = set()
    for family, links in zip(decisions["family"], decisions["uncertain_with"]):
        for other in links.split():
            if other not in families or family == other:
                raise ValueError("待定关系只能引用不同的已核读家族。")
            uncertain.add(frozenset((family, other)))
    return mapping, uncertain


def content_digest(template_anchors, sample) -> str:
    # 绑定核读时实际见到的文本，而非只相信可随清洗版本变化的 T 编号。
    payload = [sorted(template_anchors), sorted(sample)]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()


def compare_pairs(before: pd.DataFrame, after: pd.DataFrame, evidence: pd.DataFrame,
                  families: set, uncertain: set):
    def repeated(df):
        return set(df.loc[df["in_repeat_graph"], ["u", "v"]].itertuples(index=False, name=None))

    old, new = repeated(before), repeated(after)
    old_counts = before.set_index(["u", "v"])["templates"].to_dict()
    new_counts = after.set_index(["u", "v"])["templates"].to_dict()
    by_pair = {key: g for key, g in evidence.groupby(["u", "v"])}
    records = []
    for key in sorted(old | new):
        change = "retained" if key in old and key in new else ("gained" if key in new else "lost")
        status, cross_day, event_a, event_b = "no_repeat", False, "", ""
        if key in new:
            current = by_pair[key]
            known = current.loc[current["template"].isin(families)]
            # 日期用事件的固定起点，而不是任一账号的发帖日。
            examples = known.sort_values("event")[["template", "event", "event_date"]]
            status = "outside_review" if len(known) < len(current) else "unresolved"
            for (a, ea, da), (b, eb, db) in combinations(examples.itertuples(index=False, name=None), 2):
                if a != b and frozenset((a, b)) not in uncertain:
                    status, cross_day, event_a, event_b = "distinguishable", da != db, ea, eb
                    if cross_day:
                        break
        records.append((*key, change, old_counts.get(key, 0), new_counts.get(key, 0),
                        status, cross_day, event_a, event_b))
    return pd.DataFrame.from_records(records, columns=[
        "u", "v", "change", "exact_before", "families_after", "support", "distinct_across_dates",
        "witness_event_a", "witness_event_b"])


def run(source: Path, out: Path, ledger: Path) -> dict:
    provenance = json.loads((ledger / "source.json").read_text("utf-8"))
    baseline = json.loads((source / "manifest.json").read_text("utf-8"))
    if baseline["input_sha256"] != provenance["input_sha256"]:
        raise ValueError("工作簿不同，不应用本次核读决策。")
    posts = pd.read_parquet(source / "posts.parquet", columns=[
        "excel_row", "account", "time", "body", "body_chars", "reason", "template"])
    rows = posts.loc[posts["template"].notna()].copy()
    cfg = baseline["config"]
    old = {m: pd.read_parquet(source / f"w{m}/edges.parquet") for m in cfg["windows_minutes"]}
    scope = {t for m, edges in old.items() for t in repeat_evidence(source / f"w{m}", edges)["template"]}
    decisions = pd.read_csv(ledger / "templates.csv", keep_default_na=False)
    mapping, uncertain = validate_decisions(decisions, rows, scope)
    sample, population = unknown_sample(posts, cfg["seed"])
    labels = pd.read_csv(ledger / "unknown.csv")
    if (set(sample["excel_row"]) != set(labels["excel_row"]) or labels["excel_row"].duplicated().any()
            or not labels["label"].isin(["related", "unrelated", "unclear"]).all()):
        raise ValueError("未知项抽样与核读记录不符。")
    by_row = posts.set_index("excel_row")["body"]
    digest = content_digest(
        zip(decisions["exact_template"], decisions["anchor_row"], decisions["anchor_row"].map(by_row)),
        zip(sample["excel_row"], sample["body"]))
    if digest != provenance["review_text_sha256"]:
        raise ValueError("核读原文发生变化，请重新核读。")

    out.mkdir(parents=True, exist_ok=False)
    sample.merge(labels.rename(columns={"reason": "review_note"}), on="excel_row").to_json(
        out / "unknown_review.jsonl", orient="records", lines=True, force_ascii=False, date_format="iso")
    population.rename("unique_bodies").to_csv(out / "unknown_strata.csv")
    rows["exact_template"] = rows["template"]
    rows["template"] = rows["exact_template"].replace(mapping)
    rows[["excel_row", "exact_template", "template"]].to_parquet(out / "row_templates.parquet", index=False)
    families = set(mapping.values())
    result = {"input_sha256": baseline["input_sha256"], "config": cfg, "review_text_sha256": digest,
              "decision_files": {name: workbook_hash(ledger / name) for name in ("templates.csv", "unknown.csv")},
              "graph_input_rows": len(rows), "reviewed_exact": len(mapping), "reviewed_families": len(families),
              "unknown_population": int(population.sum()), "sample_counts": labels["label"].value_counts().to_dict(),
              "windows": {}}
    stable, distinguishable = [], []
    for m, prior in old.items():
        folder = out / f"w{m}"
        stats, pairs = build_graph(rows, m, cfg, folder)
        edges = pd.read_parquet(folder / "edges.parquet")
        after = repeat_evidence(folder, edges)
        starts = pd.read_parquet(folder / "events.parquet").set_index("event")["start"]
        after["event_date"] = pd.to_datetime(after["event"].map(starts)).dt.date
        changes = compare_pairs(prior, edges, after, families, uncertain)
        changes.to_csv(folder / "pair_review.csv", index=False)
        clear = changes.loc[changes["support"] == "distinguishable"]
        stable.append(pairs)
        distinguishable.append(set(clear[["u", "v"]].itertuples(index=False, name=None)))
        result["windows"][m] = {
            **stats, "changes": changes["change"].value_counts().to_dict(),
            "support": changes["support"].value_counts().to_dict(),
            "distinct_across_dates": int(changes["distinct_across_dates"].sum()),
        }
    result["repeat_pairs_in_all_windows"] = len(set.intersection(*stable))
    result["distinguishable_in_all_windows"] = len(set.intersection(*distinguishable))
    (out / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="不存在的新目录")
    args = parser.parse_args()
    try:
        run(args.baseline, args.output, PROJECT / "reviews")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(args.output)


if __name__ == "__main__":
    main()
