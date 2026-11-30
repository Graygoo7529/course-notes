"""从已核读的关系和已评分账号中选复核对象；不推断操作者身份。"""

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

REVIEW_PERCENTILE = 90


def coordinated(short: pd.DataFrame, long: pd.DataFrame, unresolved: set) -> pd.DataFrame:
    # 两次切窗的事件 ID 不同；用双方的实际原行核对同一次发布。
    key = ["u", "v", "template", "row_u", "row_v"]
    shared = short.merge(long[key], on=key, validate="one_to_one")
    selected = []
    for _, pair in shared.groupby(["u", "v"]):
        dates = pair.groupby("template")["event_date"].agg(set).to_dict()
        compatible = nx.Graph()
        for a in dates:
            for b in dates:
                if a < b and frozenset((a, b)) not in unresolved:
                    compatible.add_edge(a, b)
        # 同一对伙伴，至少三份两两可区分的内容，且这些证据跨日。
        groups = [sorted(fs) for fs in nx.find_cliques(compatible)
                  if len(fs) >= 3 and len(set.union(*(dates[f] for f in fs))) >= 2]
        if groups:
            best = min(groups, key=lambda fs: (-len(fs), fs))
            selected.append(pair.loc[pair["template"].isin(best)])
    return pd.concat(selected, ignore_index=True) if selected else shared.iloc[:0].copy()


def burst_windows(pool: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    eligible = accounts.loc[accounts["percentile"] >= REVIEW_PERCENTILE, "account"]
    posts = pool.loc[pool["account"].isin(eligible) & pool["comparable"]].sort_values(["time", "excel_row"])
    posts = posts.drop_duplicates(["account", "body", "time"])
    chosen = []
    for _, rows in posts.groupby(["account", "body"], sort=False):
        if len(rows) < 10:
            continue
        seconds = rows["time"].to_numpy(dtype="datetime64[s]").astype(np.int64)
        ends = np.searchsorted(seconds, seconds + 3600, side="right")
        counts = ends - np.arange(len(rows))
        starts = np.flatnonzero(counts == counts.max())
        if counts[starts[0]] >= 10:
            # 每种正文取次数最多的一段；并列时取跨度最短、再取开始最早。
            i = min(starts, key=lambda k: (seconds[ends[k] - 1] - seconds[k], k))
            window = rows.iloc[i:ends[i]][["account", "excel_row", "time"]].copy()
            window["anchor_row"] = window["excel_row"].iloc[0]
            chosen.append(window)
    columns = ["account", "excel_row", "time", "anchor_row"]
    return pd.concat(chosen, ignore_index=True) if chosen else pd.DataFrame.from_records([], columns=columns)


def candidate_tables(pairs: pd.DataFrame, bursts: pd.DataFrame, accounts: pd.DataFrame):
    endpoints = pd.concat([pairs[["event", "template", side, f"time_{side}", f"row_{side}", other]].set_axis(
        ["event", "family", "account", "time", "excel_row", "peer"], axis=1)
        for side, other in [("u", "v"), ("v", "u")]], ignore_index=True)
    schedule = endpoints.drop(columns="peer").drop_duplicates("excel_row").sort_values(["time", "account"])
    summary = []
    for acct, rows in endpoints.groupby("account"):
        summary.append((acct, "跨账号协同分发", "、".join(sorted(rows["peer"].unique())),
                        rows["family"].nunique(), rows["excel_row"].nunique(),
                        rows["time"].dt.date.nunique(), None, None))
    percentiles = accounts.set_index("account")["percentile"]
    for _, rows in bursts.groupby(["account", "anchor_row"]):
        acct = rows["account"].iloc[0]
        span = int((rows["time"].max() - rows["time"].min()).total_seconds())
        summary.append((acct, "单账号批量重发", "", 1, len(rows), rows["time"].dt.date.nunique(),
                        span, round(float(percentiles[acct]), 2)))
    candidates = pd.DataFrame.from_records(summary, columns=[
        "账号代号", "复核线索", "同组直接伙伴", "涉及文案数", "见证发布次数", "见证日期数",
        "同文批次跨度_秒", "行为异常百分位"])
    return candidates, schedule


def write_evidence(dest: Path, candidates: pd.DataFrame, schedule: pd.DataFrame, bursts: pd.DataFrame):
    candidates.to_csv(dest / "候选账号.csv", encoding="utf-8-sig", index=False)
    common = schedule.rename(columns={"family": "文案或批次"}).assign(复核线索="跨账号协同分发")
    single = bursts.assign(文案或批次=bursts["anchor_row"].map(lambda n: f"首行{n}"), 复核线索="单账号批量重发")
    records = pd.concat([common, single], ignore_index=True).rename(columns={
        "account": "账号代号", "time": "发表时间", "excel_row": "Sheet1原行"})
    records[["复核线索", "账号代号", "文案或批次", "发表时间", "Sheet1原行"]].to_csv(
        dest / "候选证据.csv", encoding="utf-8-sig", index=False)
