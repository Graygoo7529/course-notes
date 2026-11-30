"""不使用外部模型或盲测预测，从冻结的两轮产物生成课程作业数据和图。"""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import shutil

import networkx as nx
import pandas as pd
from sklearn.ensemble import IsolationForest

from .audit import PROJECT, workbook_hash
from .behavior import modeling_features
from .html_report import load_witnesses, render
from .posts import select_accounts
from .shortlist import burst_windows, candidate_tables, coordinated, write_evidence
from .submission_figures import CHAPTER_FIGURES, publish_figures


def scopes(posts: pd.DataFrame, row_templates: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """只在旧规则召回池内进一步收窄；同一家族的所有成员取同一口径。"""
    pool = posts.loc[posts["relevance"] == "related"].merge(
        row_templates.rename(columns={"template": "family"}), on="excel_row", how="left",
        validate="one_to_one")
    if not pool["template"].fillna("").eq(pool["exact_template"].fillna("")).all():
        raise ValueError("两轮模板或原行不一致")
    body = pool["body"]
    brand = body.str.contains("农夫山泉|娃哈哈|哇哈哈")
    both = body.str.contains("农夫山泉") & body.str.contains("娃哈哈|哇哈哈")
    direct = (brand & body.str.contains(
        "抵制|网暴|抹黑|舆论风波|舆论争议|虚假宣传|虚假广告|商业恩怨|下架|停售|第一桶金|不正当竞争"
    )) | (both & body.str.contains("支持|选择|销量|股价|没有|找不到|货架|缺货|断货|价格战|竞争|回应|澄清"))
    background = body.str.contains("宗庆后|宗馥莉|钟睒睒") & body.str.contains(
        "缅怀|怀念|去世|悼念|祭奠|离世|逝世|创业|生平|接班|继承|追思|一路走好")
    pool["scope"] = "unclear"
    pool.loc[background, "scope"] = "background"
    pool.loc[direct, "scope"] = "direct"
    checked = pool["family"].map(labels)
    pool["scope"] = checked.fillna(pool["scope"])
    pool["scope_source"] = checked.notna().map({True: "family_review", False: "rule"})
    if pool.groupby("family")["scope"].nunique().gt(1).any():
        raise ValueError("不能删除半个家族并沿用旧事件边界")
    return pool


def scoped_pairs(evidence: pd.DataFrame, allowed: set, reviewed: set, unresolved: set):
    """事件仅以家族和时间划分。整族筛选后沿用事件，重新计数边，而非筛旧边标签。"""
    ev = evidence.loc[evidence["template"].isin(allowed)]
    pairs = ev.groupby(["u", "v"], as_index=False).agg(
        weight=("weight", "sum"), families=("template", "nunique"), events=("event", "nunique"))
    candidates = pairs.loc[pairs["families"] >= 2]
    hits = ev.merge(candidates[["u", "v"]], on=["u", "v"], validate="many_to_one")
    proofs = []
    for (u, v), group in hits.groupby(["u", "v"]):
        if not set(group["template"]).issubset(reviewed):
            raise ValueError("重复边含未核家族；应扩充台账，不能默认可区分")
        # 优先选跨日证据；同等条件按事件 ID，保证原行可复现。
        best = None
        events = group.sort_values("event")[["template", "event", "event_date"]]
        for (a, ea, da), (b, eb, db) in combinations(events.itertuples(index=False, name=None), 2):
            if a != b and frozenset((a, b)) not in unresolved:
                best = (u, v, ea, eb, da != db)
                if da != db:
                    break
        if best:
            proofs.append(best)
    proof = pd.DataFrame.from_records(proofs, columns=["u", "v", "event_a", "event_b", "cross_day"])
    core = candidates.merge(proof, on=["u", "v"], validate="one_to_one")
    return core, hits.merge(proof[["u", "v"]], on=["u", "v"], validate="many_to_one"), len(candidates)


def individual_evidence(table: pd.DataFrame, population: pd.Series, hits: pd.DataFrame, seed: int):
    z = modeling_features(table)
    model = IsolationForest(n_estimators=200, max_samples=min(256, len(z)),
                            contamination="auto", random_state=seed)
    scored = table.copy()
    scored["anomaly"] = -model.fit(z).score_samples(z)
    scored["percentile"] = scored["anomaly"].rank(method="average", pct=True) * 100
    accounts = pd.DataFrame({"account": sorted(population.dropna().unique())}).merge(
        scored, how="left", on="account", validate="one_to_one")
    endpoints = pd.concat([hits[[side, "template"]].rename(columns={side: "account"})
                           for side in ("u", "v")], ignore_index=True)
    breadth = endpoints.groupby("account")["template"].nunique()
    # 没有保留下来的邻居 -> 0 个家族；不足以建模的异常百分位始终缺失。
    accounts["breadth"] = accounts["account"].map(breadth).fillna(0).astype(int)
    return accounts


def package_report(out: Path, report_dir: Path, posts_path: Path, schedule: pd.DataFrame) -> None:
    """核验后发布单文件 HTML；原文仅限逐条核对过的匿名见证。"""
    source = PROJECT / "report"
    dest = out / "交付"
    report = (source / "课程作业报告.md").read_text("utf-8")
    # 正文是对本次数据的解释，不是套在任意新结果上的通用模板。
    stats = json.loads((out / "manifest.json").read_text("utf-8"))
    stats.pop("lock_sha256")
    digest = hashlib.sha256(json.dumps(stats, sort_keys=True).encode()).hexdigest()
    stamp = f"<!-- reviewed-summary:{digest} -->"
    if stamp not in report:
        raise ValueError(f"统计结果有变，请先核对报告数字与案例，再更新 reviewed-summary：{digest}")
    report = report.replace(stamp, "")
    csvs = ["候选账号.csv", "候选证据.csv"]
    evidence_hash = hashlib.sha256("".join((dest / f).read_text("utf-8-sig") for f in csvs).encode()).hexdigest()
    evidence_stamp = f"<!-- reviewed-evidence:{evidence_hash} -->"
    if evidence_stamp not in report:
        raise ValueError(f"候选证据有变，请复核报告再更新 reviewed-evidence：{evidence_hash}")
    report = report.replace(evidence_stamp, "")
    figures = [f"figures/{f}" for names in CHAPTER_FIGURES.values() for f in names]
    for fig in figures:
        if f"]({fig})" not in report or not (dest / fig).is_file():
            raise ValueError(f"报告缺图：{fig}")
    article = dest / "课程作业报告.md"
    article.write_text(report, "utf-8")
    shutil.copyfile(source / "汇报提纲.md", dest / "汇报提纲.md")
    witnesses = load_witnesses(dest / "候选证据.csv", posts_path, schedule)
    render(report, witnesses, dest)
    assets = [*csvs, *figures, "课程作业报告.html"]
    if report_dir.resolve() != source.resolve():
        assets.extend([article.name, "汇报提纲.md"])
    for name in assets:
        target = report_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.resolve() != (dest / name).resolve():
            shutil.copyfile(dest / name, target)


def run(base: Path, review: Path, out: Path, report_dir: Path = PROJECT / "report") -> None:
    if out.resolve().is_relative_to(report_dir.resolve()):
        raise ValueError("私有分析数据目录不能放入公开报告目录")
    for name in ("课程作业报告.md", "汇报提纲.md"):
        if not (PROJECT / "report" / name).is_file():
            raise FileNotFoundError(f"请先在本机恢复 report/{name}：核读文稿不随 Git 分发。")
    initial = json.loads((base / "manifest.json").read_text("utf-8"))
    verified = json.loads((review / "manifest.json").read_text("utf-8"))
    ledger = PROJECT / "reviews"
    if (initial["input_sha256"] != verified["input_sha256"] or initial["config"] != verified["config"]
            or verified["decision_files"]["templates.csv"] != workbook_hash(ledger / "templates.csv")):
        raise ValueError("基线、核验图和核读台账不匹配")
    cfg = initial["config"]
    decisions = pd.read_csv(ledger / "templates.csv", keep_default_na=False)
    labels = pd.read_csv(ledger / "family_scope.csv").set_index("family")["scope"]
    if (not labels.index.is_unique or set(labels.index) != set(decisions["family"])
            or not labels.isin(["direct", "background", "unclear", "unrelated"]).all()):
        raise ValueError("家族口径台账须恰好覆盖全部代表")
    unresolved = {frozenset((a, b)) for a, links in zip(decisions["family"], decisions["uncertain_with"])
                  for b in links.split()}
    posts = pd.read_parquet(base / "posts.parquet", columns=[
        "relevance", "excel_row", "template", "account", "body", "time", "comparable"])
    pool = scopes(posts, pd.read_parquet(review / "row_templates.parquet"), labels)
    out.mkdir(parents=True, exist_ok=False)
    tables = out / "tables"
    tables.mkdir()
    pool.drop(columns="body").to_parquet(tables / "scope_records.parquet", index=False)
    calendar = pd.date_range(posts["time"].min().normalize(), posts["time"].max().normalize())
    daily = pool.groupby([pool["time"].dt.normalize(), "scope"]).size().unstack(fill_value=0)
    daily = daily.reindex(index=calendar, columns=["direct", "background", "unclear", "unrelated"], fill_value=0)
    daily["retrieved"] = daily.sum(axis=1)
    daily["all_dedup"] = posts.groupby(posts["time"].dt.normalize()).size().reindex(calendar, fill_value=0)
    daily.to_csv(tables / "daily.csv", index_label="date")

    stats = {"input_sha256": initial["input_sha256"], "lock_sha256": workbook_hash(PROJECT / "uv.lock"),
             "scope_ledger_sha256": workbook_hash(ledger / "family_scope.csv"), "config": cfg,
             "family_labels": labels.value_counts().to_dict(), "scopes": {}, "windows": {}}
    views = {"direct": pool.loc[pool["scope"] == "direct"],
             "inclusive": pool.loc[pool["scope"].isin(["direct", "background"])]}
    for name, view in views.items():
        valid = view.dropna(subset=["account", "time"])
        _, eligibility = select_accounts(valid, cfg)
        stats["scopes"][name] = {"posts": len(view), "accounts": view["account"].nunique(),
                                 "graph_input": int(valid["comparable"].sum()),
                                 "graph_accounts": valid.loc[valid["comparable"], "account"].nunique(),
                                 **eligibility}
    relation_sets = {}
    for m in cfg["windows_minutes"]:
        folder = review / f"w{m}"
        evidence = pd.read_parquet(folder / "edge_evidence.parquet")
        events = pd.read_parquet(folder / "events.parquet").set_index("event")
        evidence["event_date"] = evidence["event"].map(events["start"]).dt.date
        for name, view in views.items():
            key = f"{name}_{m}"
            core, hits, n = scoped_pairs(evidence, set(view["family"].dropna()), set(labels.index), unresolved)
            graph = nx.from_pandas_edgelist(core, "u", "v", edge_attr="weight")
            sizes = sorted(map(len, nx.connected_components(graph)), reverse=True)
            stats["windows"][key] = {"candidate_pairs": n, "distinct_pairs": len(core),
                                     "cross_day": int(core["cross_day"].sum()), "nodes": len(graph),
                                     "component_sizes": sizes}
            core.to_csv(tables / f"{key}_pairs.csv", index=False)
            hits.to_parquet(tables / f"{key}_evidence.parquet", index=False)
            relation_sets[key] = set(core[["u", "v"]].itertuples(index=False, name=None))
    stats["direct_both_windows"] = len(relation_sets["direct_60"] & relation_sets["direct_30"])
    hits = pd.read_parquet(tables / "direct_60_evidence.parquet")
    feats = pd.read_parquet(base / "account_features.parquet")
    accounts = individual_evidence(feats, pool["account"], hits, cfg["seed"])
    accounts.to_parquet(tables / "account_evidence.parquet", index=False)

    # 保留案例的真实两端、两份文案与原行；该表是内部附件，不进入可分享报告。
    original = pool.set_index("excel_row")["body"]
    cards = hits.copy()
    for side in ("u", "v"):
        cards[f"body_{side}"] = cards[f"row_{side}"].map(original)
    cards.to_json(tables / "private_case_cards.jsonl", orient="records", lines=True,
                  date_format="iso", force_ascii=False)
    positive = accounts.loc[accounts["breadth"] > 0]
    stats["joint"] = {"scored": len(feats), "not_scored": int(accounts["percentile"].isna().sum()),
                      "scored_on_graph": int(positive["percentile"].notna().sum()),
                      "unscored_on_graph": int(positive["percentile"].isna().sum()),
                      "p90_on_graph": int(positive["percentile"].ge(90).sum())}
    priority = coordinated(pd.read_parquet(tables / "direct_30_evidence.parquet"), hits, unresolved)
    bursts = burst_windows(pool, accounts)
    adjudication = pd.read_csv(ledger / "burst_scope.csv").set_index("anchor_row")["scope"]
    if not adjudication.index.is_unique or set(bursts["anchor_row"]) != set(adjudication.index):
        raise ValueError("同文批量重发的原行与主题核读台账不符，请复核新批次")
    bursts = bursts.loc[bursts["anchor_row"].map(adjudication).eq("direct")]
    candidates, schedule = candidate_tables(priority, bursts, accounts)
    dest = out / "交付"
    dest.mkdir()
    write_evidence(dest, candidates, schedule, bursts)
    publish_figures(dest, schedule, bursts, accounts)
    (out / "manifest.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", "utf-8")
    package_report(out, report_dir, base / "posts.parquet", schedule)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=PROJECT / "outputs/baseline/round1")
    parser.add_argument("--review", type=Path, default=PROJECT / "outputs/review/round2-verified")
    parser.add_argument("--output", type=Path, required=True, help="新的交付目录，不覆盖旧结果")
    parser.add_argument("--report-dir", type=Path, default=PROJECT / "report", help="仅发布匿名成品，默认 report/")
    args = parser.parse_args()
    run(args.baseline, args.review, args.output, args.report_dir)


if __name__ == "__main__":
    main()
