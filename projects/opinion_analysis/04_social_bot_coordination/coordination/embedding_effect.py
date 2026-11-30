"""只应用有核读结论的候选，在冻结的直接讨论输入上重切事件，不改原报告。"""

from itertools import combinations
import json
from pathlib import Path

import pandas as pd

from .embedding import BASE, OUT
from .embedding_analysis import FINAL, LEDGER, REVIEW
from .events import build_graph
from .embedding_report import publish
from .shortlist import coordinated


def apply_judgments(existing: dict, pairs: pd.DataFrame) -> dict:
    mapping = existing.copy()
    for a, b, rep in pairs.loc[pairs["decision"].eq("merge"), ["a", "b", "representative"]].itertuples(
        index=False, name=None
    ):
        if rep not in {existing.get(a, a), existing.get(b, b)}:
            raise ValueError("归并必须指向核读过的固定代表")
        for t in (a, b, rep):
            if t in mapping and mapping[t] != rep:
                raise ValueError("拒绝覆盖原家族或链式归并")
            mapping[t] = rep
    if any(mapping[v] != v for v in mapping.values()):
        raise ValueError("代表发生链式漂移")
    for a, b in pairs.loc[~pairs["decision"].eq("merge"), ["a", "b"]].itertuples(index=False, name=None):
        if mapping.get(a, a) == mapping.get(b, b):
            raise ValueError("映射与不合并/待定核读冲突")
    return mapping


def proof(group, distinguishable):
    items = group[["template", "event_date"]].itertuples(index=False, name=None)
    dates = [da != db for (a, da), (b, db) in combinations(items, 2)
             if frozenset((a, b)) in distinguishable]
    return bool(dates), any(dates)


def graph_arm(rows, mapping, distinct, cfg, dest):
    records = rows.assign(template=rows["exact_template"].replace(mapping))
    stats, proofs, hits = {}, {}, []
    for m in (30, 60):
        folder = dest / f"w{m}"
        graph, candidates = build_graph(records, m, cfg, folder)
        evidence = pd.read_parquet(folder / "edge_evidence.parquet")
        starts = pd.read_parquet(folder / "events.parquet").set_index("event")["start"]
        evidence["event_date"] = evidence["event"].map(starts).dt.date
        valid, cross = set(), 0
        for pair, group in evidence.groupby(["u", "v"]):
            if pair not in candidates:
                continue
            accepted, cross_day = proof(group, distinct)
            if accepted:
                valid.add(pair)
                cross += int(cross_day)
        old = pd.read_csv(FINAL / f"tables/direct_{m}_pairs.csv")
        old_pairs = set(old[["u", "v"]].itertuples(index=False, name=None))
        changes = pd.DataFrame.from_records(
            [(u, v, (u, v) in old_pairs, (u, v) in candidates, (u, v) in valid)
             for u, v in sorted(old_pairs | candidates)],
            columns=["u", "v", "baseline_verified", "candidate", "verified"])
        changes.to_csv(folder / "contrast.csv", index=False)
        stats[m] = {"joint_events": graph["joint_events"], "candidate_edges": graph["candidate_edges"],
                    "repeated": len(candidates), "distinguishable": len(valid), "cross_day": cross,
                    "pending": len(candidates - valid), "retained": len(valid & old_pairs),
                    "gained": len(valid - old_pairs), "lost": len(old_pairs - valid)}
        proofs[m] = valid
        hits.append(evidence.merge(changes.loc[changes["verified"], ["u", "v"]], on=["u", "v"]))
    families = set(hits[0]["template"]) | set(hits[1]["template"])
    # 未核实的两家族组合绝不贡献三家族团；仅复用已核证的可区分关系。
    unresolved = {frozenset(pair) for pair in combinations(families, 2) if frozenset(pair) not in distinct}
    shortlist = coordinated(hits[0], hits[1], unresolved)
    shortlist.to_parquet(dest / "priority_evidence.parquet", index=False)
    return {"windows": stats, "both_windows": len(proofs[30] & proofs[60]),
            "priority_accounts": sorted(set(shortlist["u"]) | set(shortlist["v"]))}


def run(out: Path = OUT):
    manifest = json.loads((out / "embedding_manifest.json").read_text())
    experiment_source = json.loads((LEDGER / "embedding_source.json").read_text())
    if any(manifest[field] != value for field, value in experiment_source.items()):
        raise ValueError("正文指纹不同，不能移用这次核读")
    picks = pd.read_csv(out / "review_methods.csv")
    blind = pd.read_json(out / "blind_pairs.jsonl", lines=True)[["pair", "a", "b"]]
    reviewed = pd.read_csv(LEDGER / "embedding_pairs.csv", keep_default_na=False)
    labels = blind.merge(reviewed, on=["a", "b"], validate="one_to_one", how="outer", indicator=True)
    if not labels["_merge"].eq("both").all() or not labels["decision"].isin(["merge", "different", "uncertain"]).all():
        raise ValueError("候选对与本次盲核清单不符")
    judged = picks.merge(labels.drop(columns="_merge"), on="pair", validate="many_to_one")
    judged.to_csv(out / "review_results.csv", index=False)
    ledger = pd.read_csv(LEDGER / "templates.csv", keep_default_na=False)
    prior = dict(zip(ledger["exact_template"], ledger["family"]))
    uncertain = {frozenset((a, b)) for a, links in zip(ledger["family"], ledger["uncertain_with"])
                 for b in links.split()}
    existing_distinct = {frozenset(pair) for pair in combinations(set(prior.values()), 2)} - uncertain
    rows = pd.read_parquet(FINAL / "tables/scope_records.parquet")
    rows = rows.loc[rows["scope"].eq("direct") & rows["exact_template"].notna()].copy()
    rows = rows.merge(pd.read_parquet(BASE / "posts.parquet", columns=["excel_row", "body", "template"])
                      .rename(columns={"template": "source_template"}),
                      validate="one_to_one", on="excel_row")
    frozen = json.loads((FINAL / "manifest.json").read_text())
    src = json.loads((REVIEW / "manifest.json").read_text())
    cfg = src["config"]
    if (src["input_sha256"] != manifest["source_sha256"] or frozen["input_sha256"] != src["input_sha256"]
            or cfg != frozen["config"] or len(rows) != frozen["scopes"]["direct"]["graph_input"]
            or not rows["exact_template"].eq(rows["source_template"]).all()):
        raise ValueError("直接讨论子集与冻结版本未对齐")
    results = {}
    for arm in ("baseline", "tfidf", "embedding-3", "union"):
        choices = judged if arm == "union" else judged.loc[judged["method"] == arm]
        decisions = choices.drop_duplicates("pair")
        mapping = apply_judgments(prior, decisions)
        distinct = existing_distinct.copy()
        for a, b, label in decisions[["a", "b", "decision"]].itertuples(index=False, name=None):
            p = frozenset((mapping.get(a, a), mapping.get(b, b)))
            if label == "different":
                distinct.add(p)
            elif label == "uncertain":
                distinct.discard(p)
        result = graph_arm(rows, mapping, distinct, cfg, out / "graphs" / arm)
        if arm == "baseline" and any(v["lost"] or v["gained"] for v in result["windows"].values()):
            raise ValueError("不能复现已提交的主图，不继续归因于嵌入")
        result["reviewed_pairs"] = len(decisions)
        result["new_merges"] = sum(k not in prior and k != v for k, v in mapping.items())
        results[arm] = result
    (out / "effects.json").write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    publish(out, FINAL, manifest, results, judged)
    print(judged.groupby(["stratum", "method", "decision"]).size().to_string())
    for arm, r in results.items():
        print(arm, "新增映射", r["new_merges"], "60分钟", r["windows"][60], "三家族", r["priority_accounts"])


if __name__ == "__main__":
    run()
