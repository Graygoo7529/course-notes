"""固定起点闭区间事件，保留全部原行和单号时间代表。"""

from itertools import combinations

import numpy as np
import pandas as pd


def window_ids(families, seconds, minutes: int):
    """输入已按文案、时间排序，恰在右端点的记录仍在当前事件。"""
    if minutes <= 0:
        raise ValueError("窗口须大于零")
    index = []
    event, last, stop = -1, None, -1
    for key,t in zip(families, seconds, strict=True):
        if key != last or t > stop:
            event += 1
            last, stop = key, t + 60*minutes
        index.append(event)
    return index


def partition(posts: pd.DataFrame, minutes: int, mapping: dict[str,str]):
    frame = posts[["account_id","excel_row","pub_time","duration_s","body_id"]].copy()
    frame["family_id"] = frame.body_id.map(lambda k: mapping.get(k,k))
    frame = frame.sort_values(["family_id","pub_time","excel_row"]).reset_index(drop=True)
    frame["event_id"] = window_ids(frame.family_id,frame.pub_time.to_numpy(dtype="datetime64[s]").astype("int64"),minutes)
    frame["representative"] = ~frame.duplicated(["event_id","account_id"])
    events = frame.groupby("event_id",as_index=False).agg(family_id=("family_id","first"),
              start=("pub_time","min"), last_post=("pub_time","max"), n_accounts=("representative","sum"),
              n_rows=("excel_row","size"))
    events["window_end"] = events.start.to_numpy(dtype="datetime64[s]") + np.timedelta64(minutes,"m")
    return events, frame


def project(events: pd.DataFrame, members: pd.DataFrame):
    common = events.loc[events.n_accounts.ge(2)].set_index("event_id")
    data = members.loc[members.event_id.isin(common.index)]
    hot_cut = max(3, int(np.quantile(common.n_accounts, .9, method="higher"))) if len(common) else 3
    logs = []
    for eid, g in data.groupby("event_id"):
        actors = {}
        for a, h in g.groupby("account_id"):
            r = h.loc[h.representative].iloc[0]
            actors[a] = (r.pub_time, h.loc[h.duration_s.gt(0),"duration_s"].to_numpy(), r.body_id)
        e = common.loc[eid]
        for u,v in combinations(sorted(actors),2):
            tu,du,bu = actors[u]
            tv,dv,bv = actors[v]
            logs.append((u,v,eid,e.family_id,e.start.date(),int((tv-tu).total_seconds()),
                         bool(np.intersect1d(du,dv).size),1/(len(actors)-1),len(actors)>=hot_cut,bu!=bv))
    log = pd.DataFrame.from_records(logs, columns=["u","v","event_id","family_id","day","lag","duration_match",
                                                  "newman","hot","rewrite_witness"])
    log["u_first"], log["v_first"] = log.lag.gt(0), log.lag.lt(0)
    edges = log.groupby(["u","v"],as_index=False).agg(co_events=("event_id","size"),
                distinct_texts=("family_id","nunique"), distinct_days=("day","nunique"),
                same_duration_events=("duration_match","sum"), newman=("newman","sum"),
                hot_only=("hot","all"), rewrite_events=("rewrite_witness","sum"),
                u_first=("u_first","sum"), v_first=("v_first","sum"), median_lag_s=("lag","median"))
    edges["ties"] = edges.co_events - edges.u_first - edges.v_first
    edges["net_lead_u"] = (edges.u_first-edges.v_first)/edges.co_events
    edges["repeat_kind"] = np.select([edges.distinct_texts.ge(2), edges.co_events.ge(3)],
                                     ["cross_text","single_text_loop"], default="other")
    return edges, log, hot_cut
