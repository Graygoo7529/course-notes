"""3B：时间近邻、双问模型账本及星型归并。默认仅允许缓存。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .config import OUTPUTS_DIR, mask_identifiers, sha256_json, sha256_file
from .models import GLMEmbeddingClient, JevClient, PAIRWISE_SCRIPT_QUESTIONS, REVERSAL_QUESTIONS, format_pair_state
from .prepare import DEFAULT_OUT
from .rewrite_review import review_tasks

OUT = OUTPUTS_DIR / "coordination"
MIN_COSINE = .95
SCRIPT_PROB = .70  # 选中类别的概率，不是 API 的 confidence 统计量
CONTROLS = [
    ("青禾书店把蓝本撤下，红本摆满整架；店员说下周再换。",
     "青禾书店把红本撤下，蓝本摆满整架；店员说下周再换。", "opposite_or_diff_fact"),
    ("松桥今日恢复通车。记者在桥南看到早班公交已经通过。",
     "市交通部门公告：松桥的临时封闭措施于今日解除。", "independent_same_fact"),
    ("店门口三只蓝筐排成一列，先撤橙汁，再搬矿泉水，最后贴一张手写告示。",
     "门前三只蓝筐列队：橙汁先撤，矿泉水随后搬入，收尾才贴手写告示。", "script_variant"),
]


def narrative(source: Path) -> pd.DataFrame:
    posts = pd.read_parquet(source / "01_posts_clean.parquet", filters=[("text_mode", "==", "narrative")])
    ids = {s: sha256_json(s) for s in posts.body.unique()}
    return posts.assign(body_id=posts.body.map(ids))


def recall(posts: pd.DataFrame, ids: list[str], vectors: np.ndarray, threshold: float) -> pd.DataFrame:
    """每小时块与自身和下一块比较；用实际行时间过滤，再按无向正文对去重。"""
    pos = {key: i for i, key in enumerate(ids)}
    rows = posts.sort_values(["pub_time", "excel_row"])
    code = rows.body_id.map(pos).to_numpy(dtype=int)
    ts = rows.pub_time.to_numpy(dtype="datetime64[s]").astype(np.int64)
    author = rows.account_id.to_numpy()
    witness = rows.excel_row.to_numpy()
    pairs = {}
    hour = ts // 3600
    with threadpool_limits(limits=2, user_api="blas"):
        for start in np.flatnonzero(np.r_[True, np.diff(hour) != 0]):
            stop, end = np.searchsorted(hour, [hour[start] + 1, hour[start] + 2])
            sim = vectors[code[start:stop]] @ vectors[code[start:end]].T
            left, right = np.where(sim >= threshold)
            for i, j in zip(left + start, right + start):
                if j <= i or ts[j] - ts[i] > 3600 or code[i] == code[j] or author[i] == author[j]:
                    continue
                a, b = (i, j) if code[i] < code[j] else (j, i)
                key = (code[a], code[b])
                if key not in pairs:
                    pairs[key] = (ids[key[0]], ids[key[1]], float(sim[i-start, j-start]),
                                  int(witness[a]), int(witness[b]))
    return pd.DataFrame.from_records(list(pairs.values()), columns=["a", "b", "cosine", "row_a", "row_b"]
                                     ).sort_values(["a", "b"]).reset_index(drop=True)


def embed(posts: pd.DataFrame, out: Path, send: bool, threshold: float, source_hash: str) -> None:
    if not 0 < threshold <= 1:
        raise ValueError("余弦召回门槛须在 (0,1] 内")
    corpus = posts.drop_duplicates("body_id").set_index("body_id").body.sort_index()
    client = GLMEmbeddingClient()
    # 逐块提交：网络/鉴权错误不会再发送剩下数万条，成功条目可断点续算。
    chunks, tokens, fetched = [], 0, 0
    for i in range(0, len(corpus), 512):
        vec, stat = client.encode(corpus.iloc[i:i+512].to_list(), allow_network=send)
        chunks.append(vec)
        tokens += stat["tokens_used"]
        fetched += stat["network_fetched"]
    result = recall(posts, corpus.index.tolist(), np.vstack(chunks), threshold)
    result.to_parquet(out / "rewrite_recall.parquet", index=False)
    stats = dict(model=client.model, dimensions=client.dimensions, source_sha256=source_hash,
                 recall_sha256=sha256_file(out/"rewrite_recall.parquet"),
                 bodies=len(corpus), masked_unique=corpus.map(mask_identifiers).nunique(),
                 candidates=len(result), cosine=threshold, fetched_this_run=fetched, tokens_this_run=tokens)
    (out / "rewrite_recall.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(stats)


def classify(posts: pd.DataFrame, out: Path, send: bool, source_hash: str, export_blind: bool = False) -> None:
    meta = json.loads((out/"rewrite_recall.json").read_text("utf8"))
    graph = json.loads((out/"manifest.json").read_text("utf8"))
    if (source_hash != meta["source_sha256"] or source_hash != graph["source_sha256"]
            or meta["recall_sha256"] != sha256_file(out/"rewrite_recall.parquet")):
        raise ValueError("召回或字面图的数据指纹不一致，拒绝复用")
    pairs = pd.read_parquet(out / "rewrite_recall.parquet")
    baseline = pd.read_parquet(out / "03_validated_edges.parquet")
    corpus = posts.drop_duplicates("body_id").set_index("body_id").body
    client = JevClient()
    def decide(states):
        return client.decide_many(states, PAIRWISE_SCRIPT_QUESTIONS, allow_network=send, max_workers=2)[0]
    checks = decide([format_pair_state(a, b) for a, b, _ in CONTROLS])
    controls = [dict(expected=c[2], observed=r["answers"]["relation"]["choice"]) for c, r in zip(CONTROLS, checks)]
    (out / "jev_controls.json").write_text(json.dumps(controls, indent=2), encoding="utf8")
    if any(c["expected"] != c["observed"] for c in controls):
        raise ValueError("Jev 合成对照未通过，不向该协议继续发送真实候选")
    states = [format_pair_state(corpus.at[a], corpus.at[b]) for a,b in
              pairs[["a","b"]].itertuples(index=False, name=None)]
    failure = None

    def question(inputs, schema, key):
        nonlocal failure
        answers = []
        for start in range(0, len(inputs), 12):
            batch = inputs[start:start+12]
            try:
                res, _ = client.decide_many(batch, schema, allow_network=send and failure is None, max_workers=2)
                answers.extend(r["answers"][key] for r in res)
                continue
            except ValueError as exc:
                failure = str(exc)  # 鉴权、额度或协议失败：不再请求，只恢复已有项
            except RuntimeError as exc:
                if "缓存缺少" not in str(exc):
                    raise
            for state in batch:
                try:
                    res, _ = client.decide_many([state], schema, allow_network=False)
                    answers.append(res[0]["answers"][key])
                except RuntimeError as exc:
                    if "缓存缺少" not in str(exc):
                        raise
                    answers.append({})
        return answers

    answers = question(states, PAIRWISE_SCRIPT_QUESTIONS, "relation")
    pairs["model_label"] = [a.get("choice") for a in answers]
    pairs["confidence"] = [a.get("confidence") for a in answers]
    for label in PAIRWISE_SCRIPT_QUESTIONS["relation"]["criteria"]:
        pairs[f"prob_{label}"] = [a.get("probabilities", {}).get(label) for a in answers]
    need = pairs.index[pairs.model_label.eq("opposite_or_diff_fact")]
    sub = question([states[i] for i in need], REVERSAL_QUESTIONS, "reversal")
    pairs["reversal_label"] = pd.Series([a.get("choice") for a in sub], index=need, dtype="string")
    for label in REVERSAL_QUESTIONS["reversal"]["criteria"]:
        pairs[f"prob_{label}"] = pd.Series([a.get("probabilities", {}).get(label) for a in sub],
                                           index=need, dtype=float)
    pairs["pair_id"] = [sha256_json([a,b]) for a,b in pairs[["a","b"]].itertuples(index=False, name=None)]
    if export_blind:
        review_tasks(pairs,posts,baseline,out)
    else:
        pairs.to_parquet(out/"03_rewrite_candidates.parquet",index=False)
    review_meta = dict(source_sha256=source_hash, recall_sha256=meta["recall_sha256"],
                       baseline_edges_sha256=sha256_file(out/"03_validated_edges.parquet"),
                       candidates_sha256=sha256_file(out/"03_rewrite_candidates.parquet"),
                       questions_sha256=sha256_json(PAIRWISE_SCRIPT_QUESTIONS), model=client.model,
                       reversal_questions_sha256=sha256_json(REVERSAL_QUESTIONS),
                       reversal_required=len(need), reversal_pending=int(pairs.loc[need,"reversal_label"].isna().sum()),
                       classified=int(pairs.model_label.notna().sum()), pending=int(pairs.model_label.isna().sum()),
                       blind_template_exported=export_blind, stop_reason=failure)
    (out/"rewrite_review.json").write_text(json.dumps(review_meta,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print("model suggestions:",pairs.model_label.value_counts().to_dict(),"pending:",pairs.model_label.isna().sum(),
          "reversal detail:",pairs.reversal_label.value_counts().to_dict(),"pending follow-ups:",review_meta["reversal_pending"])
    if failure:
        raise RuntimeError(f"已保存未完成台账；{failure}")


def approved_stars(posts: pd.DataFrame, candidates: pd.DataFrame, reviews: pd.DataFrame) -> dict[str, str]:
    """仅接受明确的人工决定，按频次/最早时间/ID选代表，不能借用中间变体串联。"""
    if "required_review" not in candidates:
        raise ValueError("人工复核模式需先运行 classify --export-blind；Jev 对照请使用 --merge-mode jev")
    if not reviews.pair_id.is_unique or not reviews.pair_id.isin(candidates.pair_id).all():
        raise ValueError("复核清单有重复或非本轮 pair_id")
    if not candidates.loc[candidates.required_review,"pair_id"].isin(reviews.pair_id).all():
        raise ValueError("尚有必读候选没有人工核读")
    labels = set(PAIRWISE_SCRIPT_QUESTIONS["relation"]["criteria"])
    if not reviews.decision.isin(labels).all() or reviews.note.fillna("").str.strip().eq("").any():
        raise ValueError("请逐项填写四分类 decision 和核读依据 note（不自动批准）")
    accepted = candidates.merge(reviews[["pair_id","decision"]], on="pair_id")
    return star_mapping(posts, accepted[accepted.decision.eq("script_variant")],
                        accepted[accepted.decision.ne("script_variant")])


def jev_stars(posts: pd.DataFrame, candidates: pd.DataFrame, cosine: float) -> dict[str, str]:
    """首选且 prob_script_variant 达标才连边；所有已知非同稿关系均否决同簇。"""
    schema = PAIRWISE_SCRIPT_QUESTIONS["relation"]["criteria"]
    label = candidates.model_label
    if not label.isin(schema).all() or candidates.pair_id.duplicated().any():
        raise ValueError("首问未完成或存在重复 pair_id，不能发布 Jev 归并图")
    for question, required, choice, criteria in (
        ("首问", candidates.index, label, schema),
        ("反转细分", candidates.index[label.eq("opposite_or_diff_fact")], candidates.reversal_label,
         REVERSAL_QUESTIONS["reversal"]["criteria"]),
    ):
        probs = candidates.loc[required, [f"prob_{k}" for k in criteria]].to_numpy(dtype=float)
        if (not choice.loc[required].isin(criteria).all() or not np.isfinite(probs).all()
                or np.any((probs < 0) | (probs > 1)) or not np.allclose(probs.sum(axis=1), 1, atol=1e-4)):
            raise ValueError(f"{question}未完成或概率分布不合法")
    if candidates.loc[~label.eq("opposite_or_diff_fact"), "reversal_label"].notna().any():
        raise ValueError("第二问不应标记非事实差异对")
    eligible = label.eq("script_variant") & candidates.cosine.ge(cosine) & candidates.prob_script_variant.ge(SCRIPT_PROB)
    return star_mapping(posts, candidates[eligible], candidates[label.ne("script_variant")])


def star_mapping(posts: pd.DataFrame, positive: pd.DataFrame, negative: pd.DataFrame) -> dict[str, str]:
    adj: dict[str, set[str]] = {}
    veto: dict[str, set[str]] = {}
    for a,b in negative[["a","b"]].itertuples(index=False,name=None):
        veto.setdefault(a,set()).add(b)
        veto.setdefault(b,set()).add(a)
    for a,b in positive[["a","b"]].itertuples(index=False, name=None):
        adj.setdefault(a,set()).add(b)
        adj.setdefault(b,set()).add(a)
    ranks = (posts.groupby("body_id").pub_time.agg(["size","min"]).reset_index()
             .sort_values(["size","min","body_id"], ascending=[False,True,True]).body_id)
    used: set[str] = set()
    mapping = {}
    priority = {key:i for i,key in enumerate(ranks)}
    for anchor in ranks:
        if anchor not in adj or anchor in used:
            continue
        children: set[str] = set()
        for child in sorted(adj[anchor] - used,key=priority.__getitem__):
            if anchor not in veto.get(child,set()) and not (veto.get(child,set()) & children):
                children.add(child)
        if children:
            mapping.update(dict.fromkeys(children, anchor))
            used.update(children | {anchor})
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["embed","classify"])
    parser.add_argument("--send", action="store_true", help="允许向计划中的 API 发送脱敏正文")
    parser.add_argument("--export-blind", action="store_true", help="另生成可选人工盲表，自动归并不需要此项")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--cosine", type=float, default=MIN_COSINE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    posts = narrative(args.input_dir)
    source_hash = sha256_file(args.input_dir/"01_posts_clean.parquet")
    if args.stage == "embed":
        embed(posts, args.output, args.send, args.cosine, source_hash)
    else:
        classify(posts, args.output, args.send, source_hash, args.export_blind)


if __name__ == "__main__":
    main()
