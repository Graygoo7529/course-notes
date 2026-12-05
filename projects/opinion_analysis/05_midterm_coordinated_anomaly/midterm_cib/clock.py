"""样本内检验：整分发布是否跨日反复集中在相同昵称？不对单个账号作显著性判定。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SEED
from .prepare import DEFAULT_OUT


def recurrent(account_days: np.ndarray, n_days: int) -> int:
    """将同账号同日重复命中压为一次，再数覆盖两日及以上的账号。"""
    accounts = np.unique(account_days) // n_days
    return int(np.count_nonzero(np.bincount(accounts) >= 2))


def all_seconds(accounts: np.ndarray, days: np.ndarray, seconds: np.ndarray, n_days: int) -> np.ndarray:
    """按账号×秒位×日期去重后，统计每一秒位有多少账号在不止一天命中。"""
    account_seconds = np.unique((accounts * 60 + seconds) * n_days + days) // n_days
    repeated = np.unique(account_seconds[1:][account_seconds[1:] == account_seconds[:-1]])
    return np.bincount(repeated % 60, minlength=60)


def compare(posts: pd.DataFrame, draws: int, seed: int) -> tuple[dict, pd.DataFrame]:
    if draws < 1 or posts.empty:
        raise ValueError("至少需要一条记录与一次置换")
    # 同一昵称同一秒只算一个发布时刻（包括可能的多次采集快照）。
    slots = posts.drop_duplicates(["account_id", "pub_time"]).sort_values("pub_time", kind="stable")
    times = slots["pub_time"]
    accounts = pd.factorize(slots["account_id"])[0]
    days, dates = pd.factorize(times.dt.normalize())
    n_days = len(dates)
    account_days = accounts * n_days + days
    seconds = times.dt.second.to_numpy()
    # 日期×小时内整体打乱秒数，不打乱账号、发帖日期/小时或发帖量。
    groups = slots.groupby(times.dt.floor("h"), sort=False).indices.values()
    blocks = [slice(ix[0], ix[-1] + 1) for ix in groups]  # slots 已按时间排列
    observed = all_seconds(accounts, days, seconds, n_days)
    rng = np.random.default_rng(seed)
    sim = np.empty((draws, 60), dtype=int)
    for j in range(draws):
        shuffled = seconds.copy()
        for block in blocks:
            rng.shuffle(shuffled[block])
        sim[j] = all_seconds(accounts, days, shuffled, n_days)
    result = {
        "rows": len(posts), "distinct_account_times": len(slots), "days": n_days,
        "accounts_active_on_multiple_days": recurrent(account_days, n_days),
        "draws": draws, "seed": seed, "strata_date_hour": len(blocks),
        "unit": "distinct account-time", "test": "number of accounts hitting target second on >=2 distinct dates",
        "seconds": {},
    }
    for s in range(60):
        counts = sim[:, s]
        result["seconds"][f":{s:02d}"] = {
            "slots_at_second": int((seconds == s).sum()), "observed": int(observed[s]),
            "null_mean": float(counts.mean()),
            "null_central_95": np.quantile(counts, [.025, .975], method="nearest").tolist(),
            "null_ge_observed": int(np.count_nonzero(counts >= observed[s])),
        }
    result["p_00_one_sided"] = (1 + result["seconds"][":00"]["null_ge_observed"]) / (draws + 1)
    return result, pd.DataFrame({f"second_{s:02d}": sim[:, s] for s in range(60)})


def plot(summary: dict, daily: pd.DataFrame, output: Path) -> None:
    """上图仅展示可观测文本形态；下图阴影是逐秒置换区间而非同时置信带。"""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 7), layout="constrained")
    ax1, ax2 = figure.subplots(2, 1)
    modes = daily.pivot_table(index="day", columns="text_mode", values="posts", aggfunc="sum",
                              fill_value=0).sort_index()
    dates = pd.to_datetime(modes.index)
    ax1.stackplot(dates, *modes.to_numpy().T, labels=list(modes.columns), alpha=.8)
    ax1.set(ylabel="Posts", title="Available text by day (all retained posts)")
    ax1.legend(loc="upper left", ncols=2)
    from matplotlib.dates import DateFormatter
    ax1.xaxis.set_major_formatter(DateFormatter("%m-%d"))
    sec = list(summary["seconds"].values())
    x = np.arange(60)
    low, high = np.array([v["null_central_95"] for v in sec]).T
    ax2.fill_between(x, low, high, color="#a6cee3", label="95% pointwise permutation range")
    ax2.plot(x, [v["null_mean"] for v in sec], color="#126782", label="Permutation mean")
    ax2.plot(x, [v["observed"] for v in sec], ".-", color="#a84924", label="Observed")
    ax2.set(xlabel="Second within minute", ylabel="Accounts", title="Same second on two or more dates")
    ax2.legend()
    figure.savefig(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--draws", type=int, default=999)
    args = parser.parse_args()
    posts = pd.read_parquet(args.input_dir / "01_posts_clean.parquet", columns=["pub_time", "account_id"])
    summary, null = compare(posts, args.draws, SEED)
    summary["workbook_sha256"] = json.loads((args.input_dir / "manifest.json").read_text("utf-8"))["workbook_sha256"]
    payload = json.dumps(summary, indent=2)
    (args.input_dir / "clock.json").write_text(payload + "\n", encoding="utf-8")
    null.to_csv(args.input_dir / "clock_null.csv", index=False)
    plot(summary, pd.read_csv(args.input_dir / "daily.csv"), args.input_dir / "foundation.svg")
    print(json.dumps({**summary, "seconds": {k: summary["seconds"][k] for k in (":00", ":01")}}, indent=2))


if __name__ == "__main__":
    main()
