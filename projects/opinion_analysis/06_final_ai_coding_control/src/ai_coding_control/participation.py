"""Last-period robustness: coverage, title genre, repeat visitors and paired expressions."""

from __future__ import annotations

from math import comb

import numpy as np
import pandas as pd

from .corpus import DATA, Row
from .results import TABLES, classify, period_rates
from .semantic import PRIMARY, SECOND
from .supplement import OUT, PERIOD, genres


def expanded_period() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Append the 48 new threads only here. Use original predictions for the initial five."""
    base = pd.read_parquet(TABLES / "coded.parquet")
    original = base[base.period == PERIOD]
    extra = pd.read_parquet(OUT / "comments.parquet").set_index("comment_id")
    labels = pd.read_parquet(OUT / "comment.parquet")
    evidence = pd.read_parquet(OUT / "evidence.parquet")
    for f, model in ((labels, PRIMARY), (evidence, SECOND)):
        if set(f.index) != set(extra.index) or not f.model.eq(model).all():
            raise ValueError("Supplemental labels do not match the additional comments")
    added = classify(extra.join(labels))
    added["C_strict"] = evidence.C
    added["C_shared"] = added.C & added.C_strict
    columns = ["sample", "story_id", "topic", "period", "account", "parent_id", "relation",
               "relevant", "C", "C_strict", "C_shared", "T", "R", "H", "fast"]
    data = pd.concat([original[columns], added[columns]], verify_integrity=True)
    stories = pd.read_parquet(DATA / "stories.parquet")
    frozen = stories[(stories.period == PERIOD) & (stories["sample"] == "main")]
    expanded = pd.concat([frozen, pd.read_parquet(OUT / "stories.parquet")])
    expanded = expanded.set_index("story_id", verify_integrity=True)
    if set(expanded[expanded.topic == "agent"].index) != set(genres().index):
        raise ValueError("The completed stratum must equal the title list")
    counts = data.groupby("story_id").size()
    if set(counts.index) != set(expanded.index) or not counts.reindex(expanded.index).eq(expanded.listed).all():
        raise ValueError("Unexpected thread coverage")
    return data, expanded


def same_genre_null(edges: pd.DataFrame, draws: int = 9999, seed: int = 42) -> Row:
    """Reassign whole Q4 neighborhoods within identical Oct/Nov/Dec degree vectors.

    An edge is one participation, not one comment. Holding Q3 fixed, this tests
    whether the *same accounts* keep a genre preference, not whether articles
    have different popularity. Each cross-quarter participant has equal weight.
    """
    edge = edges.drop_duplicates(["account", "story_id"])
    q3 = edge[edge.month < 10].groupby("account").product_title.mean()
    q4 = edge[edge.month >= 10]
    q4_share = q4.groupby("account").product_title.mean()
    both = q3.index.intersection(q4_share.index)
    if len(both) == 0:
        raise ValueError("No accounts span the two quarters")
    x = q3.loc[both].to_numpy(dtype=float)
    y = q4_share.loc[both].to_numpy(dtype=float)
    degrees = pd.crosstab(q4.account, q4.month).loc[both].reset_index(drop=True)
    # For this statistic permuting the share is equivalent to moving the whole profile.
    rng = np.random.default_rng(seed)
    simulations = np.broadcast_to(y, (draws, len(y))).copy()
    movable = 0
    for block in degrees.groupby(list(degrees.columns)).indices.values():
        if len(block) > 1:
            movable += len(block)
            simulations[:, block] = rng.permuted(simulations[:, block], axis=1)
    observed = np.mean(x * y + (1 - x) * (1 - y))
    null = (x * simulations + (1 - x) * (1 - simulations)).mean(axis=1)
    return dict(accounts=len(both), movable=movable, observed=observed, expected=null.mean(),
                lo=np.quantile(null, .025), hi=np.quantile(null, .975),
                p_upper=(1 + np.count_nonzero(null >= observed - 1e-12)) / (draws + 1),
                seed=seed, draws=draws)


def paired_rates(frame: pd.DataFrame, fields: list[str]) -> list[Row]:
    """Compare the very same cross-genre accounts, counting each once per genre."""
    means = frame.groupby(["account", "product_title"])[fields].mean()
    results = []
    for field in fields:
        pair = means[field].unstack().reindex(columns=[False, True]).dropna()
        delta = pair[False] - pair[True]
        results.append(dict(frame=field, accounts=len(pair), product=pair[True].mean(), other=pair[False].mean(),
                            higher_other=int((delta > 0).sum()), higher_product=int((delta < 0).sum())))
    return results


def analyze_genres(data: pd.DataFrame, stories: pd.DataFrame) -> None:
    agent = data[data.topic == "agent"].copy()
    s = stories[stories.topic == "agent"].copy()
    s["product_title"] = genres().eq("product")
    s["prefix"] = s.title.str.contains(r"^(?:Show|Launch) HN:", case=False)
    s["month"] = pd.to_datetime(s.time, unit="s").dt.month
    agent = agent.join(s[["product_title", "prefix", "month"]], on="story_id")
    fields = ["C", "T", "R", "H", "fast"]
    relevant = agent[agent.relevant]
    stats = s[["sample", "title", "product_title", "prefix", "month", "visible"]].join(
        agent.groupby("story_id")[["relevant", "C_strict", "C_shared", *fields]].sum())
    stats.to_csv(OUT / "agent_threads.csv", encoding="utf-8-sig")
    comparisons = []
    permutations = []
    for grouping in ("product_title", "prefix"):
        permutations.append(dict(grouping=grouping, **same_genre_null(agent.assign(product_title=agent[grouping]))))
        for key, group in stats.groupby(grouping):
            n = group.relevant.sum()
            row = dict(grouping=grouping, product=key, threads=len(group), visible=group.visible.sum(),
                       relevant=n, empty=int(group.relevant.eq(0).sum()),
                       C_strict=group.C_strict.sum(), C_shared=group.C_shared.sum())
            for field in fields:
                row[field] = group[field].sum()
                row[f"{field}_thread_mean"] = (group[field] / group.relevant).mean()
            comparisons.append(row)
    permutations.append(dict(grouping="related", **same_genre_null(relevant)))
    for k in sorted({stats.visible.idxmax(), stats.C.idxmax()}):
        permutations.append(dict(grouping=f"without_{k}", **same_genre_null(agent[agent.story_id != k])))
    pd.DataFrame(comparisons).to_csv(OUT / "genres.csv", index=False)
    pd.DataFrame(permutations).to_csv(OUT / "permutations.csv", index=False)
    pairs = [dict(view="relevant", **r) for r in paired_rates(relevant, fields)]
    pairs.extend(dict(view="visible", **r) for r in paired_rates(agent, ["C_strict", "C_shared"]))
    pd.DataFrame(pairs).to_csv(OUT / "paired.csv", index=False)

    edges = agent.drop_duplicates(["account", "story_id"])
    degree = edges.groupby("account").size()
    replies = agent[agent.relation == "other"]
    dyads = pd.DataFrame([(*sorted((author, agent.at[parent, "account"])), story)
                          for author, parent, story in zip(replies.account, replies.parent_id, replies.story_id)])
    repeat = dyads.groupby([0, 1])[2].nunique()
    zero = int(stats.C.eq(0).sum())
    n_original = int(s["sample"].eq("main").sum())
    network = dict(accounts=len(degree), edges=len(edges), multiple=degree.gt(1).sum(),
                   cross_genre=edges.groupby("account").product_title.nunique().eq(2).sum(),
                   distinct_pairs=len(repeat), repeated_pairs=repeat.gt(1).sum(), zero_threads=zero,
                   chance_zero=comb(zero, n_original) / comb(len(s), n_original))
    pd.DataFrame([network]).to_csv(OUT / "network.csv", index=False)
    print(network)


def main() -> None:
    data, stories = expanded_period()
    rates = []
    for pool in ("original", "expanded"):
        frame = data[data["sample"] == "main"] if pool == "original" else data
        threads = stories.loc[frame.story_id.unique()]
        # Only the agent cell changed sampling fraction. Do not pool 53, 5, 5 as a time point.
        for view, obs, fields in (("related", frame[frame.relevant], ["C", "T", "R", "H"]),
                                  ("visible", frame, ["C_strict", "C_shared"])):
            for row in period_rates(obs, threads, fields, view):
                row.pop("pooled")
                rates.append(dict(pool=pool, **row))
    pd.DataFrame(rates).to_csv(OUT / "reweight.csv", index=False)
    analyze_genres(data, stories)


if __name__ == "__main__":
    main()
