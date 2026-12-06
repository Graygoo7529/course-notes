"""人工核读任务：隐藏模型建议，优先覆盖单对并稿可改变的跨稿边。"""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations, groupby, repeat
from pathlib import Path

import pandas as pd

from .coevents import window_ids
from .config import SEED, mask_identifiers


def impact_flags(posts: pd.DataFrame, pairs: pd.DataFrame, baseline: pd.DataFrame) -> list[bool]:
    """仅重切候选两份流。比较事件双方的行见证与不同文案数，不把换个 ID 算成新边。"""
    streams = {}
    needed = set(pairs.a) | set(pairs.b)
    frame = posts.loc[posts.body_id.isin(needed)].copy()
    frame["t"] = frame.pub_time.to_numpy(dtype="datetime64[s]").astype("int64")
    for b,g in frame.groupby("body_id"):
        streams[b] = sorted(g[["t","excel_row","account_id"]].itertuples(index=False,name=None))
    def supports(stream, w):
        ids = window_ids(repeat(0,len(stream)),[r[0] for r in stream],w)
        by_pair = defaultdict(set)
        for _,rows in groupby(zip(ids,stream), key=lambda item:item[0]):
            who = defaultdict(list)
            for _,(_,row,a) in rows:
                who[a].append(row)
            for u,v in combinations(sorted(who),2):
                by_pair[u,v].add((tuple(who[u]),tuple(who[v])))
        return by_pair
    @lru_cache(None)
    def old(b,w):
        return supports(streams[b],w)
    counts = {(w,u,v):n for w,u,v,n in baseline[["window_min","u","v","distinct_texts"]].itertuples(index=False,name=None)}
    def changes(a,b,w):
        x,y = old(a,w),old(b,w)
        new = supports(sorted(streams[a]+streams[b]),w)
        for key in x.keys() | y.keys() | new.keys():
            before = counts.get((w,*key),0)
            after = before - int(key in x) - int(key in y) + int(key in new)
            if max(before,after)>=2 and (before!=after or
                    x.get(key,set()) | y.get(key,set()) != new.get(key,set())):
                return True
        return False
    return [any(changes(a,b,w) for w in (60,30)) for a,b in pairs[["a","b"]].itertuples(index=False,name=None)]


def review_tasks(pairs: pd.DataFrame, posts: pd.DataFrame, baseline: pd.DataFrame, out: Path) -> None:
    corpus = posts.drop_duplicates("body_id").set_index("body_id").body
    pairs["changes_repeat_if_merged"] = impact_flags(posts,pairs,baseline)
    sample = pairs[pairs.model_label.notna()].sample(frac=1,random_state=SEED).groupby("model_label").head(15)
    pairs["audit_sample"] = pairs.index.isin(sample.index)
    pairs["required_review"] = (pairs.changes_repeat_if_merged | pairs.audit_sample |
                                pairs.model_label.isna() | pairs.model_label.eq("script_variant"))
    pairs.to_parquet(out / "03_rewrite_candidates.parquet",index=False)
    blind = pairs[pairs.required_review].sample(frac=1,random_state=SEED)
    def safe(s):
        t = mask_identifiers(s)
        return "'" + t if t.lstrip().startswith(("=", "+", "-", "@")) else t
    sheet = pd.DataFrame(dict(pair_id=blind.pair_id, text_a=blind.a.map(corpus).map(safe),
                              text_b=blind.b.map(corpus).map(safe), decision="", note="", reversal=""))
    sheet.to_csv(out/"rewrite_blind_template.csv", index=False, encoding="utf-8-sig")
    sheet.loc[blind.changes_repeat_if_merged].to_csv(
        out/"rewrite_priority_blind.csv", index=False, encoding="utf-8-sig")
