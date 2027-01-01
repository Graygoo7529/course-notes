"""Connect the three RQs by comment ID; compare replies to the same opening out of thread."""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut

from .corpus import DATA, Row
from .results import JEV, TABLES, contrast, labels
from .semantic import PRIMARY, SECOND, masked
from .supplement import OUT


def link_claims(coded: pd.DataFrame, replies: pd.DataFrame, turns: pd.DataFrame) -> None:
    """Follow explicit speed claims instead of assuming every reply is about productivity."""
    changes = labels("all", PRIMARY).query("kind == 'change'").set_index("key")
    check = labels("returns", JEV).query("task == 'change'").set_index("key")
    speed = labels("speed", SECOND).set_index("key")
    claims = coded[coded.fast]
    silent = claims[claims.authority == "na"]
    strict = silent[silent.index.isin(speed[speed.policy == "silent"].index)]
    linked = turns[turns.a1.isin(claims.index)].copy()
    linked["condition"] = changes.added
    linked["boundary"] = linked.condition.str.contains("V|A")
    linked["jev_added"] = check.added.eq("yes")
    linked["authority"] = linked.a1.map(claims.authority)
    linked["speed_check"] = linked.a1.map(speed.policy)
    linked.to_parquet(OUT / "linked_turns.parquet")
    counts = []
    for cohort, openings in (("fast", claims), ("silent", silent), ("confirmed_silent", strict)):
        branches = replies[replies.a1.isin(openings.index)]
        group = linked[linked.a1.isin(openings.index)]
        boundary = group[group.boundary]
        counts.append(dict(
            cohort=cohort, claims=len(openings), with_reply=branches.a1.nunique(),
            with_return=branches.dropna(subset=["a2"]).a1.nunique(), returns=branches.a2.count(),
            comparable_openings=group.a1.nunique(), comparable_turns=len(group),
            added=group.added.sum(), boundary_turns=len(boundary), boundary_openings=boundary.a1.nunique(),
            boundary_stories=boundary.story_id.nunique(), jev_added=boundary.jev_added.sum(),
            kept=boundary.revision.eq("keep").sum(),
        ))
    pd.DataFrame(counts).to_csv(OUT / "linked_counts.csv", index=False)


def branches(coded: pd.DataFrame, replies: pd.DataFrame) -> pd.DataFrame:
    edges = replies.set_index("b").copy()
    edges["partner"] = coded.account
    edges[PRIMARY] = coded.reply.reindex(edges.index).where(edges.a1.map(coded.relevant), "na")
    edges[JEV] = labels("replies", JEV).set_index("key").loc[edges.index, "reply"]
    edges["agreement"] = edges[PRIMARY].where(edges[PRIMARY].eq(edges[JEV]), "na")
    return edges


def visibility(edges: pd.DataFrame, turns: pd.DataFrame) -> pd.DataFrame:
    """Keep every branch in the denominator, even branches with no later public statement."""
    check = labels("returns", JEV).query("task == 'change'").set_index("key")
    added = {PRIMARY: turns.index[turns.added], JEV: check.index[check.added.eq("yes")]}
    added["agreement"] = added[PRIMARY].intersection(added[JEV])
    results = []
    for source, hits in added.items():
        pool = edges.assign(stance=edges[source], visible=edges.index.isin(hits))
        if pool.loc[pool.visible, "a2"].isna().any():
            raise ValueError("An observed addition requires a direct return")
        results.append(dict(source=source, **contrast(pool, True, "visible")))
    return pd.DataFrame(results)


def reply_features(coded: pd.DataFrame, branches: pd.DataFrame) -> pd.DataFrame:
    raw = pd.read_parquet(DATA / "comments.parquet").set_index("comment_id")
    edges = branches.copy()
    edges["posted"] = coded.time
    edges["delay"] = edges.posted - edges.a1.map(coded.time)
    answer_time = edges.a2.map(coded.time)
    edges["returned"] = (answer_time - edges.posted).le(86400)
    first = answer_time.groupby(edges.a1).transform("min")
    edges["before_return"] = first.isna() | edges.posted.lt(first)
    text = raw.text.reindex(edges.index).map(masked)
    edges["length"] = np.log1p(text.str.len())
    edges["question"] = text.str.contains("?", regex=False).astype(float)
    edges["lag"] = np.log1p(edges.delay / 60)
    # Choose the first reply before looking at its stance or the eventual outcome.
    return (edges[edges.delay.between(0, 86400)].sort_values(["posted", "b"])
            .drop_duplicates(["a1", "partner"]))


def pairs(edges: pd.DataFrame, source: str) -> pd.DataFrame:
    """Pair a returned and unreturned reply within each opening; same-stance pairs count too."""
    pool = edges[edges[source].isin(["support", "challenge"])].copy()
    pool["challenge"] = pool[source].eq("challenge").astype(float)
    features = ["length", "question", "lag", "challenge"]
    records = []
    for a1, group in pool.groupby("a1"):
        if group.returned.nunique() < 2:
            continue
        x = group[features].to_numpy(dtype=float)
        for win, lose in product(np.flatnonzero(group.returned), np.flatnonzero(~group.returned)):
            records.append(dict(a1=a1, story_id=group.story_id.iloc[0], answered=group.index[win],
                                unanswered=group.index[lose], **dict(zip(features, x[win] - x[lose]))))
    return pd.DataFrame(records)


def predict(frame: pd.DataFrame) -> pd.DataFrame:
    """Mirrored pairwise logistic regression. Each training opening gets total weight one."""
    folds = LeaveOneGroupOut()
    weights = 1 / (2 * frame.groupby("a1").a1.transform("size").to_numpy())
    scores = frame[["story_id", "a1", "answered", "unanswered", "challenge"]].copy()
    for name, features in (("baseline", ["length", "question", "lag"]),
                           ("stance", ["length", "question", "lag", "challenge"])):
        x = frame[features].to_numpy()
        margin = np.empty(len(x))
        for train, test in folds.split(x, groups=frame.story_id):
            model = LogisticRegression(fit_intercept=False, C=1, max_iter=1000)
            model.fit(np.vstack([x[train], -x[train]]), np.repeat([1, 0], len(train)),
                      sample_weight=np.tile(weights[train], 2))
            margin[test] = model.decision_function(x[test])
        scores[f"{name}_hit"] = (margin > 0).astype(float) + .5 * (margin == 0)
        scores[f"{name}_loss"] = np.logaddexp(0, -margin)
    return scores


def summarize(scores: pd.DataFrame, source: str) -> Row:
    metrics = ["baseline_hit", "stance_hit", "baseline_loss", "stance_loss"]
    groups = scores.groupby(["story_id", "a1"])[metrics].mean()
    # Keep both feature sets paired in the same resampled discussions.
    diff = groups.stance_hit - groups.baseline_hit
    blocks = diff.groupby(level="story_id").agg(["sum", "size"])
    rng = np.random.default_rng(42)
    indices = rng.integers(len(blocks), size=(5000, len(blocks)))
    draws = blocks["sum"].to_numpy()[indices].sum(axis=1) / blocks["size"].to_numpy()[indices].sum(axis=1)
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(source=source, threads=len(blocks), openings=len(groups), pairs=len(scores),
                different=int(scores.challenge.ne(0).sum()), **groups.mean().to_dict(),
                delta=diff.mean(), low=lo, high=hi)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    coded = pd.read_parquet(TABLES / "coded.parquet")
    replies = pd.read_parquet(DATA / "replies.parquet").query("sample == 'main'")
    turns = pd.read_parquet(TABLES / "dialogues.parquet")
    link_claims(coded, replies, turns)
    pool = branches(coded, replies)
    visibility(pool, turns).to_csv(OUT / "visibility.csv", index=False)
    edges = reply_features(coded, pool)
    results, checks = [], []
    for source in (PRIMARY, JEV, "agreement"):
        scores = predict(pairs(edges, source))
        scores.to_parquet(OUT / f"pairs-{source}.parquet", index=False)
        results.append(summarize(scores, source))
        for check, keep in (("before_return", edges.before_return), ("no_question", edges.question.eq(0))):
            pool = edges[keep].assign(stance=edges[source])
            checks.append(dict(source=source, check=check, **contrast(pool, True, "returned")))
    pd.DataFrame(checks).to_csv(OUT / "reply_checks.csv", index=False)
    table = pd.DataFrame(results)
    table.to_csv(OUT / "ranking.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
