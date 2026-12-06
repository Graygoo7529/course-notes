"""第 3 步：从原行独立重建字面、Jev 对照或人工核读图（离线）。"""

import argparse
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from .bicm import evaluate
from .coevents import partition, project
from .config import OUTPUTS_DIR, SEED, sha256_file, sha256_json
from .prepare import DEFAULT_OUT
from .models import JEV_HOST, JEV_MODEL, PAIRWISE_SCRIPT_QUESTIONS, REVERSAL_QUESTIONS
from .rewrites import MIN_COSINE, OUT, SCRIPT_PROB, approved_stars, jev_stars, narrative
from .swap_null import swap_check


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf8")


def tag_scale(source: Path) -> pd.DataFrame:
    tags = pd.read_parquet(source / "01_posts_clean.parquet",filters=[("text_mode","==","tag_only")])
    tags = tags.loc[~tags.ambiguous_tag & tags.tag_seq.str.len().ge(3)].copy()
    tags["body_id"] = tags.tag_seq.map(lambda seq:sha256_json(list(seq)))
    rows = []
    for w in (60,30):
        e,m = partition(tags,w,{})
        multi = e[e.n_accounts.ge(2)]
        rows.append(dict(window_min=w,input_posts=len(tags),multi_events=len(multi),
                         tag_strings=multi.family_id.nunique(),posts=multi.n_rows.sum(),
                         accounts=m.loc[m.event_id.isin(multi.event_id),"account_id"].nunique()))
    return pd.DataFrame(rows)


def methods(edges):
    return {"co_events>=2":edges.co_events.ge(2), "distinct_texts>=2":edges.distinct_texts.ge(2),
            "Newman>=1":edges.newman.ge(1), "BiCM .01":edges.q_main.le(.01),
            "BiCM .01 cross-text":edges.q_main.le(.01)&edges.distinct_texts.ge(2),
            "BiCM .01 full-activity":edges.q_full.le(.01)}


def compare_windows(edge_tables):
    summary = []
    for w,table in edge_tables.items():
        for name,mask in methods(table).items():
            sub = table[mask]
            graph = nx.from_pandas_edgelist(sub,"u","v")
            other = edge_tables[90-w]
            alt = other[methods(other)[name]]
            a,b = set(zip(sub.u,sub.v)),set(zip(alt.u,alt.v))
            summary.append(dict(window_min=w,method=name,edges=len(a),accounts=len(graph),
                    largest_component=max(map(len,nx.connected_components(graph)),default=0),
                    hot_only_fraction=sub.hot_only.mean(),intersection=len(a&b),
                    jaccard=len(a&b)/len(a|b) if a|b else np.nan))
    return pd.DataFrame(summary)


def run(source: Path, output: Path, anomaly: Path, draws: int, review: Path | None,
        jev_cosine: float | None = None) -> dict:
    from .coordination_figures import figures
    posts = narrative(source)
    mapping = {}
    mode = "literal"
    baseline = None
    parent = output
    source_hash = sha256_file(source/"01_posts_clean.parquet")
    provenance = {}
    if review or jev_cosine is not None:
        meta = json.loads((parent/"rewrite_review.json").read_text("utf8"))
        if (meta["source_sha256"] != source_hash or meta["candidates_sha256"] != sha256_file(parent/"03_rewrite_candidates.parquet")
                or meta["baseline_edges_sha256"] != sha256_file(parent/"03_validated_edges.parquet")
                or json.loads((parent/"manifest.json").read_text("utf8"))["source_sha256"] != source_hash):
            raise ValueError("底表、字面图或候选核读台账版本不一致")
        baseline = pd.read_parquet(parent/"03_validated_edges.parquet")
        candidates = pd.read_parquet(parent/"03_rewrite_candidates.parquet")
    if jev_cosine is not None:
        if review or jev_cosine not in (MIN_COSINE, .99):
            raise ValueError("Jev 两档自动对照不可混用人工判断")
        recall = json.loads((parent/"rewrite_recall.json").read_text("utf8"))
        if (meta["model"] != JEV_MODEL or meta["questions_sha256"] != sha256_json(PAIRWISE_SCRIPT_QUESTIONS)
                or meta.get("reversal_questions_sha256") != sha256_json(REVERSAL_QUESTIONS)
                or meta["recall_sha256"] != sha256_file(parent/"rewrite_recall.parquet")
                or meta["recall_sha256"] != recall["recall_sha256"] or recall["source_sha256"] != source_hash
                or recall["cosine"] != MIN_COSINE or len(candidates) != recall["candidates"]
                or meta["pending"] or meta["reversal_pending"] or meta["stop_reason"]):
            raise ValueError("Jev 协议、召回版本或两次判别完整性不满足发布条件")
        mode = f"jev_cosine_{jev_cosine:.2f}"
        mapping = jev_stars(posts,candidates,jev_cosine)
        output = parent/"jev_merged"
        if jev_cosine == .99:
            output = output/"cosine_099"
        provenance = dict(model=JEV_MODEL, host=JEV_HOST, cosine=jev_cosine, min_script_prob=SCRIPT_PROB,
                          candidates_sha256=meta["candidates_sha256"], recall_sha256=meta["recall_sha256"],
                          baseline_edges_sha256=meta["baseline_edges_sha256"],
                          candidates=int(candidates.cosine.ge(jev_cosine).sum()))
    elif review:
        mode = "reviewed"
        reviews = pd.read_csv(review, dtype=str, keep_default_na=False)
        mapping = approved_stars(posts,candidates,reviews)
        audit = candidates.merge(reviews,on="pair_id",validate="one_to_one")
        opposite = audit.loc[audit.decision.eq("opposite_or_diff_fact")].copy()
        if len(opposite) and ("reversal" not in opposite or not opposite.reversal.isin(["yes","no","unclear"]).all()):
            raise ValueError("事实不同/反转的复核对须填写 reversal=yes/no/unclear")
        output = parent/"reviewed"
    output.mkdir(parents=True, exist_ok=True)
    event_tables, member_tables, logs, fits, swaps, edge_tables = [], [], {}, {}, {}, {}
    for w in (60,30):
        events,members = partition(posts,w,mapping)
        edges,log,hot_cut = project(events,members)
        inc = members.loc[members.representative, ["event_id","account_id"]]
        common = inc.loc[inc.event_id.isin(events.loc[events.n_accounts.ge(2),"event_id"])]
        edges["p_main"], edges["q_main"], main_fit = evaluate(common, edges, False)
        edges["p_full"], edges["q_full"], full_fit = evaluate(inc, edges, True)
        edges["significant"] = edges.q_main.le(.01)
        edges["pass_full_activity_bicm"] = edges.q_full.le(.01)
        gained = "new_after_jev" if jev_cosine is not None else "new_after_review"
        edges[gained] = False
        if baseline is not None:
            old = baseline[baseline.window_min.eq(w)&baseline.significant]
            edges[gained] = edges.significant & ~pd.MultiIndex.from_frame(edges[["u","v"]]).isin(
                pd.MultiIndex.from_frame(old[["u","v"]]))
        fits[w] = dict(main=main_fit,full=full_fit,hot_event_min_size=hot_cut)
        swaps[w] = swap_check(events,common,edges.loc[edges.significant],draws,SEED)
        event_tables.append(events.assign(window_min=w,scope=mode))
        member_tables.append(members.assign(window_min=w,scope=mode))
        logs[w] = log
        edge_tables[w] = edges.assign(window_min=w,scope=mode)
    pd.concat(event_tables).to_parquet(output/"03_bipartite_events.parquet",index=False)
    members = pd.concat(member_tables)
    members.to_parquet(output/"03_event_members.parquet",index=False)
    all_edges = pd.concat(edge_tables.values())
    all_edges.to_parquet(output/"03_validated_edges.parquet",index=False)
    if baseline is not None:
        keys = ["window_min","u","v"]
        cols = keys+["co_events","distinct_texts","significant","q_main","pass_full_activity_bicm"]
        suffix = "_jev" if jev_cosine is not None else "_reviewed"
        changes = baseline[cols].merge(all_edges[cols],on=keys,how="outer",suffixes=("_literal",suffix))
        changes.to_parquet(output/"03_edge_comparison.parquet",index=False)
        write_json(output/("03_jev_mapping.json" if jev_cosine is not None else "03_approved_mapping.json"),mapping)
    if jev_cosine is not None:
        candidates.loc[candidates.cosine.ge(jev_cosine) & candidates.model_label.eq("opposite_or_diff_fact")].to_parquet(
            output/"03_opposite_or_diff_fact.parquet", index=False)
    elif review:
        pd.crosstab(audit.loc[audit.audit_sample,"decision"],audit.loc[audit.audit_sample,"model_label"]).to_csv(
            output/"03_blind_audit.csv")
        opposite.to_parquet(output/"03_opposite_or_diff_fact.parquet",index=False)
    compare_windows(edge_tables).to_csv(output/"03_method_comparison.csv",index=False)
    write_json(output/"03_swap_null_summary.json",swaps)
    tag_scale(source).to_csv(output/"03_tag_bursts_supplement.csv",index=False)
    scored = pd.read_parquet(anomaly/"02_account_anomalies.parquet").set_index("account_id")
    figures(edge_tables[60],logs[60],members[members.window_min.eq(60)],scored,output)
    summary = dict(scope=mode,narrative_posts=len(posts),accounts=posts.account_id.nunique(),
                   bodies=posts.body_id.nunique(), mapped=len(mapping),fits=fits,
                   source_sha256=source_hash,
                   anomaly_sha256=sha256_file(anomaly/"02_account_anomalies.parquet"),
                   review_sha256=sha256_file(review) if review else None, **provenance)
    write_json(output/"manifest.json",summary)
    return summary


def run_jev(source: Path, parent: Path, anomaly: Path, draws: int) -> pd.DataFrame:
    """两档分别切事件、拟合与校正；比较的是具体无向昵称对，而非只减总边数。"""
    literal = pd.read_parquet(parent/"03_validated_edges.parquet")
    results = []
    for cosine, path in [(MIN_COSINE, parent/"jev_merged"), (.99, parent/"jev_merged/cosine_099")]:
        manifest = run(source,parent,anomaly,draws,None,jev_cosine=cosine)
        merged = pd.read_parquet(path/"03_validated_edges.parquet")
        for w in (60,30):
            for kind in ("all","cross_text","single_text_loop"):
                def pairs(table):
                    selected = table[table.window_min.eq(w) & table.significant]
                    if kind != "all":
                        selected = selected[selected.repeat_kind.eq(kind)]
                    return set(zip(selected.u,selected.v))
                old, new = pairs(literal), pairs(merged)
                results.append(dict(cosine=cosine, mapped=manifest["mapped"], window_min=w, kind=kind,
                                    literal=len(old), jev=len(new), retained=len(old & new),
                                    gained=len(new-old), lost=len(old-new)))
    comparison = pd.DataFrame(results)
    comparison.to_csv(parent/"jev_merged/03_cosine_comparison.csv",index=False)
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir",type=Path,default=DEFAULT_OUT)
    parser.add_argument("--anomaly-dir",type=Path,default=OUTPUTS_DIR/"anomaly")
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--draws",type=int,default=199)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--review",type=Path,help="人工核读 CSV；归并重算写入独立 reviewed 子目录")
    modes.add_argument("--merge-mode",choices=["jev"],help="使用完整双问账本，离线重算两档模型对照")
    args = parser.parse_args()
    if args.merge_mode == "jev":
        print(run_jev(args.input_dir,args.output,args.anomaly_dir,args.draws).to_string(index=False))
    else:
        print(json.dumps(run(args.input_dir,args.output,args.anomaly_dir,args.draws,args.review),indent=2))


if __name__=="__main__":
    main()
