"""在同一正文集上做等预算检索对照。这里不发网络请求，也不按余弦阈值归并。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from .audit import PROJECT, workbook_hash
from .embedding import DIM, MODEL, OUT, digest

LEDGER = PROJECT / "reviews"
FINAL = PROJECT / "outputs/model-figures"
REVIEW = PROJECT / "outputs/review/round2-verified"
K, SEED = 20, 20261129


def retrieve(matrix, ids: list[str], probes: list[tuple[str, str]], k: int = K):
    """分块精确余弦；矩阵行已 L2 归一化，并按模板 ID 排序以打破平分。"""
    index = {t: i for i, t in enumerate(ids)}
    ranks, neighbors = [], []
    targets: dict[int, list[int]] = {}
    for a, b in probes:
        targets.setdefault(index[a], []).append(index[b])
    for start in range(0, len(ids), 96):
        scores = matrix[start:start + 96] @ matrix.T
        if issparse(scores):
            scores = scores.toarray()
        scores = np.asarray(scores)
        for offset, row in enumerate(scores):
            i = start + offset
            row[i] = -np.inf
            order = np.argsort(-row, kind="stable")[:len(ids) - 1]
            for j in targets.get(i, []):
                ranks.append((ids[i], ids[j], int(np.flatnonzero(order == j)[0]) + 1, float(row[j])))
            for rank, j in enumerate(order[:k], 1):
                neighbors.append((ids[i], ids[j], rank, float(max(-1., min(1., row[j])))))
    columns = ["query", "neighbor", "rank", "cosine"]
    return (pd.DataFrame.from_records(neighbors, columns=columns),
            pd.DataFrame.from_records(ranks, columns=columns))


def review_queue(near, texts, ledger, scope):
    """两路等额 top-1；一个随机层、一个优先检查对建图有影响的高覆盖层。"""
    reps = dict(zip(ledger["exact_template"], ledger["family"]))
    direct = scope.loc[scope["scope"].eq("direct")].dropna(subset="exact_template")
    freq = direct.groupby("exact_template")["account"].nunique().sort_index().sort_values(
        ascending=False, kind="stable")
    hot = sorted(freq.index[:12])
    pool = sorted(set(texts["template"]) - set(reps) - set(hot))
    rng = np.random.default_rng(SEED)
    random_queries = sorted(rng.choice(pool, 24, replace=False).tolist())
    strata = {**dict.fromkeys(random_queries, "random"), **dict.fromkeys(hot, "high_coverage")}
    # 已经归入同一家族的配对不占新核读名额。
    eligible = near.loc[near["query"].isin(strata)].copy()
    eligible = eligible.loc[eligible["query"].replace(reps) != eligible["neighbor"].replace(reps)]
    picks = eligible.sort_values("rank").drop_duplicates(["method", "query"]).copy()
    if len(picks) != 2 * len(strata):
        raise ValueError("部分查询缺少候选，不能按相同预算比较")
    picks["stratum"] = picks["query"].map(strata)
    pairs = sorted({tuple(sorted((a, b))) for a, b in zip(picks["query"], picks["neighbor"])})
    rng.shuffle(pairs)
    mapping = {pair: f"P{i:03d}" for i, pair in enumerate(pairs, 1)}
    picks["pair"] = [mapping[tuple(sorted((a, b)))] for a, b in zip(picks["query"], picks["neighbor"])]
    body = texts.set_index("template")["input"]
    blind = [{"pair": mapping[a, b], "a": a, "b": b, "text_a": body[a], "text_b": body[b]} for a, b in pairs]
    return picks.sort_values(["stratum", "query", "method"]), pd.DataFrame(blind)


def compare(out: Path) -> None:
    corpus = pd.read_parquet(out / "corpus.parquet")
    ids = corpus["template"].tolist()
    metadata = json.loads((out / "embedding_manifest.json").read_text("utf-8"))
    vectors = np.load(out / "vectors.npy", allow_pickle=False)
    if (workbook_hash(out / "vectors.npy") != metadata["vectors_sha256"]
            or digest([MODEL, DIM, list(zip(ids, corpus["input"]))]) != metadata["corpus_sha256"]
            or vectors.shape != (len(ids), DIM) or ids != sorted(set(ids))
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)):
        raise ValueError("本地矩阵和输入索引不一致")
    lex = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True,
                          norm="l2", dtype=np.float32).fit_transform(corpus["input"])
    labels = pd.read_csv(LEDGER / "templates.csv", keep_default_na=False)
    positives = list(labels.loc[labels["exact_template"] != labels["family"],
                                ["exact_template", "family"]].itertuples(index=False, name=None))
    probes = positives + [("T03375", "T03369")]  # 高重合、缺货品牌对调
    near, evaluated = [], []
    with threadpool_limits(limits=4, user_api="blas"):
        for method, features in [("tfidf", lex), ("embedding-3", vectors)]:
            neighbors, results = retrieve(features, ids, probes)
            near.append(neighbors.assign(method=method))
            results["type"] = ["known_variant" if (a, b) in positives else "opposite_claim"
                               for a, b in zip(results["query"], results["neighbor"])]
            evaluated.append(results.assign(method=method))
    matches = pd.concat(near, ignore_index=True)
    matches.to_parquet(out / "neighbors.parquet", index=False)
    pd.concat(evaluated, ignore_index=True).to_csv(out / "probe_ranks.csv", index=False)
    scope = pd.read_parquet(FINAL / "tables/scope_records.parquet", columns=["exact_template", "scope", "account"])
    picks, blind = review_queue(matches, corpus, labels, scope)
    picks.to_csv(out / "review_methods.csv", index=False)
    blind.to_json(out / "blind_pairs.jsonl", orient="records", lines=True, force_ascii=False)
    overlap = near[0].merge(near[1], on=["query", "neighbor"])
    shared = overlap.groupby("query").size().reindex(ids, fill_value=0)
    metrics = {"queries": len(ids), "per_query": K, "top20_mean_overlap": float(shared.mean()),
               "top20_median_overlap": float(shared.median()),
               "same_first": int((overlap["rank_x"].eq(1) & overlap["rank_y"].eq(1)).sum())}
    (out / "retrieval.json").write_text(json.dumps(metrics, indent=2) + "\n", "utf-8")
    print(f"{len(ids)} 篇 × 两种方法 × Top-{K}；{len(picks)} 个核读推荐，去重为 {len(blind)} 对。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    compare(parser.parse_args().output)
