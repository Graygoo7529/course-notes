"""Reproduce the three RQs from frozen labels, never contacting a model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .corpus import DATA, Row
from .semantic import OUT, PRIMARY, SECOND
from .verify import JEV

TABLES = OUT / "tables"
FRAMES = ["T", "C", "T_only", "C_only", "both", "neither", "I", "R", "Q", "P", "team"]


def labels(stage: str, model: str) -> pd.DataFrame:
    df = pd.read_parquet(OUT / f"{stage}-{model}.parquet")
    if not df.model.eq(model).all() or df.duplicated(["task" if model == JEV else "kind", "key"]).any():
        raise ValueError(f"Wrong model or duplicate rows: {stage}/{model}")
    return df


def classify(df: pd.DataFrame) -> pd.DataFrame:
    """Unassessed items stay in the coverage denominator, not in stance percentages."""
    out = df.copy()
    out["relevant"] = out.scope == "in"
    for k in "TIRQWPH":
        out[k] = out["flags"].str.contains(k, na=False)
    out["C"] = out.relevant & out.gap.ne("na")
    out["team"] = out.gap.eq("team")
    out["fast"] = out.speed.eq("fast")
    out["human"] = out.H
    out["T_only"] = out["T"] & ~out.C
    out["C_only"] = out.C & ~out["T"]
    out["both"] = out.C & out["T"]
    out["neither"] = out.relevant & ~out.C & ~out["T"]
    return out


def audit(primary: pd.DataFrame, other: pd.DataFrame, jev: pd.DataFrame, key: list[Row]) -> pd.DataFrame:
    """Exact categorical agreement and symmetric positive agreement, without a gold rater."""
    rows = []
    for task in ("comment", "reply", "change"):
        ids = [r["b"] if task == "change" else r["right"] for r in key if r["kind"] == task]
        kind = "change" if task == "change" else "comment"
        views = {}
        for model, source in ((PRIMARY, primary), (SECOND, other)):
            x = source[source.kind == kind].set_index("key").loc[ids]
            if task == "comment":
                views[model] = classify(x)[["relevant", "fast", "human", "T", "C", "I", "R", "P"]]
            elif task == "reply":
                views[model] = x.reply.fillna("na").to_frame()
            else:
                views[model] = pd.DataFrame({
                    "added": np.where(x.scope != "in", "na", np.where(x.added == "-", "no", "yes")),
                    "revised": x.revision.map({"keep": "no", "revise": "yes"}).fillna("na"),
                }, index=x.index)
        ref = views[PRIMARY]
        j = jev[jev.task == task].set_index("key").loc[ids, ref.columns]
        views[JEV] = j.eq("yes") if task == "comment" else j
        for model in (SECOND, JEV):
            for field in ref:
                a, b = ref[field], views[model][field]
                positive = True if task == "comment" else "challenge" if task == "reply" else "yes"
                n1, n2 = int(a.eq(positive).sum()), int(b.eq(positive).sum())
                both = int((a.eq(positive) & b.eq(positive)).sum())
                rows.append(dict(task=task, field=field, check=model, n=len(a), agree=int((a == b).sum()),
                                 primary_pos=n1, check_pos=n2, both=both,
                                 pos_agree=2 * both / (n1 + n2) if n1 + n2 else None))
    return pd.DataFrame(rows)


def period_rates(frame: pd.DataFrame, periods: pd.DataFrame, fields: list[str], view: str) -> list[Row]:
    """Equal threads per topic; perturb one thread at a time, never replace empty cells by zero."""
    rows = []
    for period, data in frame.groupby("period"):
        group = periods[periods.period == period]
        by_thread = data.groupby("story_id")[fields].mean()
        weights = group.groupby("topic").candidates.first()
        if set(group.topic) != set(group.loc[by_thread.index].topic):
            raise ValueError(f"Missing entire topic in {period}")
        by_topic = by_thread.groupby(group.topic).mean()
        fixed = by_topic.mean()
        mix = by_topic.mul(weights, axis=0).sum() / weights.sum()
        leave_one = []
        for sid in by_thread.index:
            subset = by_thread.drop(sid).groupby(group.topic).mean()
            if len(subset) == len(weights):
                leave_one.append(subset.mean())
        sensitivity = pd.DataFrame(leave_one, columns=pd.Index(fields))
        for field in fields:
            rows.append(dict(view=view, period=period, frame=field, count=int(data[field].sum()),
                             n=len(data), threads=len(by_thread), pooled=data[field].mean(),
                             mix=mix[field], fixed=fixed[field], low=sensitivity[field].min(),
                             high=sensitivity[field].max(), **by_topic[field].to_dict()))
    return rows


def cohort(data: pd.DataFrame) -> pd.DataFrame:
    """Each handle has weight one per year, even if it posts many comments."""
    by_user = data.groupby(["account", "year"])[["C", "T", "R"]].mean().reset_index()
    common = by_user.groupby("account").year.nunique().eq(2)
    by_user["shared"] = by_user.account.map(common)
    common_cells = data.groupby(["account", "topic"]).year.transform("nunique") == 2
    comparable = by_user.account.isin(data.loc[common_cells, "account"])
    rows = []
    for name, group in (("year_only", by_user[~by_user.shared]), ("shared", by_user[by_user.shared]),
                        ("comparable_all_topics", by_user[comparable])):
        for year, g in group.groupby("year"):
            rows.append(dict(group=name, year=year, accounts=len(g), **g[["C", "T", "R"]].mean().to_dict()))
    # Paired user × topic changes first, then average topics within each user.
    cells = data[common_cells].groupby(["account", "year", "topic"])[["C", "T", "R"]].mean()
    for year, g in cells.groupby(level="year"):
        users = g.groupby(level="account").mean()
        rows.append(dict(group="shared_topic", year=year, accounts=len(users), **users.mean().to_dict()))
    return pd.DataFrame(rows)


def timeline(data: pd.DataFrame) -> pd.DataFrame:
    """First observation and first prefix spanning two stories and three accounts."""
    rows = []
    for label in ("technical", "cognitive", "T", "C", "T_shared", "C_shared"):
        hits = data[data[label]].sort_values(["time", "comment_id"])
        if hits.empty:
            continue
        recurring = hits[(~hits.account.duplicated()).cumsum().ge(3) &
                         (~hits.story_id.duplicated()).cumsum().ge(2)]
        for event, sub in (("first", hits), ("recurring", recurring)):
            if not sub.empty:
                rows.append(dict(label=label, event=event, comment_id=sub.index[0],
                                 utc=pd.to_datetime(sub.time.iloc[0], unit="s", utc=True)))
    return pd.DataFrame(rows)


def contrast(data: pd.DataFrame, matched: bool, outcome: str) -> Row:
    """Within-story contrasts; the stricter check compares distinct partners of the same opening."""
    unit = "a1" if matched else "story_id"
    d = data[data.stance.isin(["challenge", "support"])].copy()
    if matched:
        # Do not let the same respondent supply both sides of a matched comparison.
        d = d[d.groupby(["a1", "partner"]).stance.transform("nunique") == 1]
    groups = d.groupby([unit, "stance"])[outcome].mean().unstack().reindex(columns=["challenge", "support"])
    groups = groups.dropna()
    kept = d[d[unit].isin(groups.index)]
    result = dict(units=len(groups), n=len(kept), threads=kept.story_id.nunique())
    if groups.empty:
        return result
    delta = groups.challenge - groups.support
    result.update(challenge=groups.challenge.mean(), support=groups.support.mean(), difference=delta.mean())
    # Resample whole threads, keeping all their matched openings together.
    if kept.story_id.nunique() >= 20:
        cluster = kept.groupby(unit)["story_id"].first()
        blocks = delta.groupby(cluster).agg(["sum", "size"])
        rng = np.random.default_rng(42)
        indices = rng.integers(len(blocks), size=(5000, len(blocks)))
        bootstrap = blocks["sum"].to_numpy()[indices].sum(axis=1) / blocks["size"].to_numpy()[indices].sum(axis=1)
        result.update(low=np.quantile(bootstrap, .025), high=np.quantile(bootstrap, .975))
    return result


def conversations(comments: pd.DataFrame, primary: pd.DataFrame, jev: pd.DataFrame,
                  replies: pd.DataFrame, jev_replies: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    edges = replies[replies["sample"] == "main"].set_index("b").copy()
    edges["partner"] = comments.account.reindex(edges.index)
    edges["stance"] = comments.reply.reindex(edges.index).fillna("na")
    edges["parent_in"] = edges.a1.map(comments.relevant)
    edges["returned"] = edges.a2.notna()
    candidates = edges[edges.parent_in & edges.stance.ne("na")]
    returned = edges.dropna(subset=["a2"])
    change = primary[primary.kind == "change"].set_index("key")
    if set(change.index) != set(returned.index):
        raise ValueError("Mismatched return pool")
    p = returned[returned.parent_in & returned.stance.ne("na") & change.scope.reindex(returned.index).eq("in")].copy()
    p["added"] = change.added.reindex(p.index).ne("-")
    p["revision"] = change.revision.reindex(p.index)
    jev_edges = edges.copy()
    jev_edges["stance"] = jev_replies.set_index("key").loc[edges.index, "reply"]
    j = jev_edges.dropna(subset=["a2"]).copy()
    if not j.stance.equals(jev[jev.task == "reply"].set_index("key").loc[j.index, "reply"]):
        raise ValueError("Jev return and reply snapshots disagree")
    j["added"] = jev[jev.task == "change"].set_index("key").loc[j.index, "added"]
    j = j[j.stance.ne("na") & j.added.ne("na")].copy()
    j["added"] = j.added.eq("yes")
    results, tables = [], []
    for name, pool, group in ((PRIMARY, candidates, p), (JEV, jev_edges[jev_edges.stance.ne("na")], j)):
        rates = pool.groupby("stance").returned.agg(size="size", returned="sum")
        rates = rates.join(group.groupby("stance").added.agg(eligible="size", added="sum"))
        tables.append(rates.assign(model=name).reset_index())
        for outcome, subset in (("returned", pool), ("added", group)):
            for matched in (False, True):
                results.append(dict(model=name, outcome=outcome, matched=matched, **contrast(subset, matched, outcome)))
    # A sensitivity check, not a consensus truth label. First responses only, fixed follow-up.
    agreed = candidates[candidates.stance.eq(jev_edges.stance.reindex(candidates.index))].copy()
    results.append(dict(model="agreement", outcome="returned", matched=True, **contrast(agreed, True, "returned")))
    agreed["posted"] = comments.time.reindex(agreed.index)
    agreed["day"] = (agreed.a2.map(comments.time) - agreed.posted).le(86400)
    for hours in (24, 1):
        window = agreed[(agreed.posted - agreed.a1.map(comments.time)) <= hours * 3600]
        window = window.sort_values(["posted", "b"]).drop_duplicates(["a1", "partner"])
        results.append(dict(model="agreement", outcome=f"reply_{hours}h_return_24h", matched=True,
                            **contrast(window, True, "day")))
    return p, pd.concat(tables, ignore_index=True), pd.DataFrame(results)


def main() -> None:
    primary = labels("all", PRIMARY)
    raw = pd.read_parquet(DATA / "comments.parquet").set_index("comment_id")
    stories = pd.read_parquet(DATA / "stories.parquet").set_index("story_id")
    stories = stories[stories["sample"] == "main"]
    preds = primary[primary.kind == "comment"].set_index("key")
    if set(preds.index) != set(raw.index):
        raise ValueError("Mismatched comment pool")
    all_rows = classify(raw.join(preds))
    main_rows = all_rows[all_rows["sample"] == "main"].copy()
    main_rows["year"] = main_rows.period.str[:4]
    data = main_rows[main_rows.relevant].copy()
    TABLES.mkdir(parents=True, exist_ok=True)

    def save(name: str, table: pd.DataFrame) -> None:
        table.to_csv(TABLES / f"{name}.csv", index=False, encoding="utf-8-sig")

    save("coverage", all_rows.groupby(["sample", "period", "scope"]).agg(n=("story_id", "size")).reset_index())
    save("authority", pd.crosstab(data.speed, data.authority).reset_index())
    fast = data[data.fast]
    speed = labels("speed", SECOND).set_index("key")
    if set(fast.index) != set(speed.index):
        raise ValueError("Mismatched productivity audit")
    save("speed_check", pd.crosstab(fast.authority, speed.policy).reset_index())
    save("speed_evidence", pd.crosstab(fast.H, speed.policy).reset_index())
    save("fast_accounts", pd.get_dummies(fast.authority, dtype=float).groupby(fast.account).mean().reset_index())
    save("workflow", data.groupby(["period", "workflow"]).agg(n=("C", "size"), C=("C", "sum"),
                                                              T=("T", "sum"), R=("R", "sum")).reset_index())
    save("cohort", cohort(data))
    save("threads", data.groupby(["period", "topic", "story_id"])[FRAMES].sum()
         .join(data.groupby("story_id").size().rename("n"), on="story_id").reset_index())

    # Only the full second pass can discover cases missed by the first pass.
    evidence = labels("evidence", SECOND).set_index("key")
    if set(evidence.index) != set(main_rows.index):
        raise ValueError("Mismatched full evidence pass")
    proposed = all_rows[all_rows["T"] | all_rows.C]
    recheck = labels("positive", JEV).set_index("key")
    if set(recheck.index) != set(proposed.index):
        raise ValueError("Mismatched positive audit")
    for k in ("C", "T", "P"):
        main_rows[f"{k}_strict"] = evidence[k]
        main_rows[f"{k}_shared"] = main_rows[k] & main_rows[f"{k}_strict"]
        main_rows[f"{k}_jev"] = main_rows[k] & (recheck[k].eq("yes") & recheck.relevant.eq("yes")).reindex(
            main_rows.index, fill_value=False)
    checks = [k + suffix for k in ("C", "T", "P") for suffix in ("", "_strict", "_shared", "_jev")]
    rates = period_rates(data, stories, FRAMES, "on_topic")
    rates.extend(period_rates(main_rows, stories, checks, "all_visible"))
    save("periods", pd.DataFrame(rates))
    save("overlap", main_rows.groupby("year")[checks].sum().reset_index())
    save("timeline", timeline(main_rows))
    main_rows.drop(columns="text").join(evidence[["quote_C", "quote_T", "quote_W"]]).to_parquet(TABLES / "coded.parquet")

    key = json.loads((OUT.parent / "review/key.json").read_text(encoding="utf-8"))
    save("audit", audit(primary, labels("blind", SECOND), labels("blind", JEV), key))
    p, by_stance, comparisons = conversations(main_rows, primary, labels("returns", JEV),
                                              pd.read_parquet(DATA / "replies.parquet"), labels("replies", JEV))
    save("responses", by_stance)
    save("contrasts", comparisons)
    save("changes", pd.crosstab(p.revision, p.added).reset_index())
    p.to_parquet(TABLES / "dialogues.parquet")
    print(f"Main: {len(data)}/{len(main_rows)} relevant comments; {len(p)} comparable returns")
    print(comparisons.to_string(index=False))


if __name__ == "__main__":
    main()
