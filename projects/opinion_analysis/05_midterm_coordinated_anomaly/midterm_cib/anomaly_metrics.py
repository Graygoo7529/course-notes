"""单帖互动与单号发布序列；没有使用跨账号共发边或生态标签。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DISPLAY_CAP

MIN_TIMES = 5
MIN_GAPS = 3
STEP_TOLERANCE = 2
# 研究用的半开分箱，而非平台显示值到真实互动数的反向映射。
LIKE_EDGES = np.array([0, 5, 10, 30, 50, 80, 100, 200, 300, 400, 500, 600, 700, 800, 900,
                       1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 8000, 10000,
                       15000, 20000, 30000, 40000, 50000, 80000, DISPLAY_CAP])


def post_metrics(posts: pd.DataFrame) -> pd.DataFrame:
    cols = ["excel_row", "account_id", "likes", "shares", "likes_at_cap", "shares_at_cap"]
    table = posts[cols].copy().set_index("excel_row", verify_integrity=True)
    valid = table.loc[~(table.likes_at_cap | table.shares_at_cap)].copy()
    if not valid.likes.between(0, DISPLAY_CAP - 1).all():
        raise ValueError("点赞观测值超出研究分箱")
    ix = np.searchsorted(LIKE_EDGES, valid.likes, side="right") - 1
    valid["bin_lower"], valid["bin_upper"] = LIKE_EDGES[ix], LIKE_EDGES[ix + 1]
    peers = valid.groupby("bin_lower")["shares"]
    valid["bin_n"] = peers.transform("size")
    # P_emp(S >= s | 点赞分档)，含自身和所有并列者；零分享不会因并列而进上尾。
    valid["share_tail"] = peers.rank(method="max", ascending=False) / valid.bin_n
    valid["high_share"] = (valid.share_tail.le(.01) & valid.shares.ge(20)).astype("boolean")
    valid["over_bin_upper"] = (valid.shares.gt(valid.bin_upper) & valid.shares.ge(20)).astype("boolean")
    exact = valid.groupby("likes")["shares"]
    valid["exact_like_n"] = exact.transform("size")
    valid["exact_tail"] = exact.rank(method="max", ascending=False) / valid.exact_like_n
    valid["high_share_exact"] = (valid.exact_tail.le(.01) & valid.shares.ge(20)).astype("boolean")
    return table.join(valid.drop(columns=table.columns)).reset_index()


def modal_step(gaps: np.ndarray) -> tuple[int, int]:
    """整数秒上 ±2 秒带的最大命中数。并列选最窄带，再选较小步长。"""
    ordered = np.sort(gaps)
    stops = np.searchsorted(ordered, ordered + 2 * STEP_TOLERANCE, side="right")
    counts = stops - np.arange(len(ordered))
    hit = int(counts.max())
    options = np.flatnonzero(counts == hit)
    spans = ordered[stops[options] - 1] - ordered[options]
    lo = options[np.argmin(spans)]
    return int((ordered[lo] + ordered[stops[lo] - 1]) // 2), hit


def rhythm(times: np.ndarray) -> dict:
    """输入单号升序、不重复的 Unix 秒；会话按间隔 >1h 切开。"""
    end = np.searchsorted(times, times + 3600, side="left")
    hour_counts = end - np.arange(len(times))
    best_hour = int(np.argmax(hour_counts))
    sessions = np.split(times, np.flatnonzero(np.diff(times) > 3600) + 1)
    # 先按长度选会话（同长取最早），避免事后挑一个最整齐的短会话。
    session = max(sessions, key=len)
    gaps = np.diff(session)
    row = dict(hour_n=int(hour_counts[best_hour]), hour_fraction=hour_counts[best_hour] / len(times),
               hour_start=pd.Timestamp(int(times[best_hour]), unit="s"), session_gaps=len(gaps),
               session_start=pd.Timestamp(int(session[0]), unit="s"),
               session_end=pd.Timestamp(int(session[-1]), unit="s"),
               step_s=np.nan, step_hits=np.nan, step_fraction=np.nan, step_run=np.nan)
    if len(gaps) >= MIN_GAPS:
        step, hits = modal_step(gaps)
        positions = np.flatnonzero(np.abs(gaps - step) <= STEP_TOLERANCE)
        run = max(map(len, np.split(positions, np.flatnonzero(np.diff(positions) != 1) + 1)))
        row.update(step_s=step, step_hits=hits, step_fraction=hits / len(gaps), step_run=run)
    return row


def account_metrics(posts: pd.DataFrame, interactions: pd.DataFrame) -> pd.DataFrame:
    by = "account_id"
    slots = posts[[by, "pub_time"]].drop_duplicates().sort_values([by, "pub_time"])
    slots["day"] = slots.pub_time.dt.normalize()
    slots["sec"] = slots.pub_time.dt.second
    acc = slots.groupby(by).agg(n_times=("sec", "size"), days=("day", "nunique"))
    acc["n_posts"] = posts.groupby(by).size()
    for second in (0, 1):
        days = slots.loc[slots.sec.eq(second)].groupby(by).day.nunique()
        acc[f"days_{second:02}"] = days.reindex(acc.index, fill_value=0)
    zero, one = acc.days_00.ge(2), acc.days_01.ge(2)
    acc["clock_group"] = np.select([zero & one, zero, one], ["both", "00_only", "01_only"], default="neither")
    hits = slots.sec.isin([0, 1]).groupby(slots[by]).sum()
    acc["boundary_fraction"] = hits / acc.n_times
    acc["eligible"] = acc.n_times.ge(MIN_TIMES)
    rhythms = {k: rhythm(g.pub_time.to_numpy(dtype="datetime64[s]").astype("int64"))
               for k, g in slots.loc[slots[by].isin(acc.index[acc.eligible])].groupby(by)}
    if not rhythms:
        raise ValueError(f"没有达到 {MIN_TIMES} 个不同时刻的账号")
    acc = acc.join(pd.DataFrame.from_dict(rhythms, orient="index"))

    texts = (posts.loc[posts.text_mode.isin(["short_slogan", "narrative"])]
             .drop_duplicates([by, "pub_time", "body"]).groupby(by).body)
    acc["body_n"] = texts.size().reindex(acc.index, fill_value=0)
    acc["body_reuse"] = (1 - texts.nunique() / acc.body_n).where(acc.body_n >= 3)
    durations = posts.loc[posts.duration_s.gt(0)].drop_duplicates([by, "pub_time", "duration_s"])
    freq = durations.duration_s.value_counts(normalize=True)
    bins = durations.groupby([by, "duration_s"]).size().to_frame("n").reset_index()
    bins["weighted_pairs"] = bins.n * (bins.n - 1) * -np.log2(bins.duration_s.map(freq))
    d = bins.groupby(by)
    acc["duration_n"] = d.n.sum().reindex(acc.index, fill_value=0)
    acc["duration_reuse"] = (1 - d.size() / acc.duration_n).where(acc.duration_n >= 3)
    denom = (acc.duration_n * (acc.duration_n - 1)).where(acc.duration_n >= 3)
    acc["duration_weighted"] = d.weighted_pairs.sum() / denom
    it = interactions.groupby(by).high_share
    acc["uncapped_n"] = it.count()
    acc["high_share_fraction"] = it.mean().astype(float)
    return acc.sort_index()
