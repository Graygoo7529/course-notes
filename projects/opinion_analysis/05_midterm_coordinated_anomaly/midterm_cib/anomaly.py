"""第二步：在本地生成异常复核表、匹配对照、案例原行与论文图 2/3。"""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .anomaly_metrics import MIN_GAPS, MIN_TIMES, STEP_TOLERANCE, account_metrics, post_metrics
from .config import OUTPUTS_DIR, SEED, sha256_file
from .prepare import DEFAULT_OUT

FEATURES = ("hour_fraction", "boundary_fraction", "body_reuse", "duration_weighted",
            "high_share_fraction", "step_fraction")
MATCH_METRICS = ("hour_fraction", "step_fraction", "body_reuse", "duration_weighted", "high_share_fraction")


def prioritize(acc: pd.DataFrame) -> pd.DataFrame:
    """按可观测维度打分，缺测既不填 0 也不作为特征。分位相对于注明的参照集。"""
    out = acc.copy()
    out["if_percentile"] = np.nan
    out["if_features"] = ""
    out["if_reference_n"] = 0
    active = acc.loc[acc.eligible, list(FEATURES)]
    masks = active.notna()
    for mask in masks.drop_duplicates().to_numpy():
        columns = list(active.columns[mask])
        reference = active.dropna(subset=columns)
        target = masks.index[(masks == mask).all(axis=1)]
        model = IsolationForest(n_estimators=200, random_state=SEED)
        model.fit(reference[columns])
        score = pd.Series(-model.score_samples(reference[columns]), index=reference.index)
        out.loc[target, "if_percentile"] = score.rank(method="average", pct=True).loc[target] * 100
        out.loc[target, "if_features"] = ",".join(columns)
        out.loc[target, "if_reference_n"] = len(reference)
    return out


def match_clock(acc: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """同发帖量档、同活跃天数；以有可比对照的复现账号数加权，而非按全库账号数加权。"""
    multi = acc.loc[acc.eligible & acc.days.ge(2)].copy()
    multi["volume"] = pd.cut(multi.n_times, [4, 7, 14, 29, np.inf], labels=["5–7", "8–14", "15–29", "30+"])
    cells = []
    for (volume, days), stratum in multi.groupby(["volume", "days"], observed=True):
        ctrl = stratum.loc[stratum.clock_group.eq("neither")]
        for group in ("any", "00_only", "01_only", "both"):
            exposed = stratum.loc[stratum.clock_group.ne("neither") if group == "any" else stratum.clock_group.eq(group)]
            if exposed.empty:
                continue
            for feature in MATCH_METRICS:
                x, y = exposed[feature].dropna(), ctrl[feature].dropna()
                cells.append(dict(volume=volume, days=days, group=group, feature=feature,
                                  cases=len(x), controls=len(y), case_mean=x.mean(), control_mean=y.mean()))
    fields = ["volume", "days", "group", "feature", "cases", "controls", "case_mean", "control_mean"]
    table = pd.DataFrame.from_records(cells, columns=fields)
    summaries = []
    for _, part in table.groupby(["group", "feature"]):
        valid = part.loc[part.cases.gt(0) & part.controls.gt(0)]
        def weighted(col: str) -> float:
            return float(np.average(valid[col], weights=valid.cases)) if len(valid) else np.nan
        summaries.append(dict(group=part.group.iloc[0], feature=part.feature.iloc[0], cases_observed=part.cases.sum(),
                              cases_matched=valid.cases.sum(), controls_available=valid.controls.sum(),
                              case_mean=weighted("case_mean"), control_mean=weighted("control_mean")))
    return table, pd.DataFrame.from_records(summaries)


def case_rows(posts: pd.DataFrame, interactions: pd.DataFrame, acc: pd.DataFrame) -> pd.DataFrame:
    """按明确指标取对照案例，不把孤立森林最高分当作身份标签。"""
    tables = []
    active = acc[acc.eligible]
    def add(kind: str, pool: pd.DataFrame, order: list[str]) -> None:
        if pool.empty:
            return
        ident = pool.sort_values(order, ascending=False, kind="stable").index[0]
        info = acc.loc[ident]
        records = posts[posts.account_id.eq(ident)]
        if kind == "fixed_step":
            records = records.loc[records.pub_time.between(info.session_start, info.session_end)]
        if kind == "hour_burst":
            start = pd.Timestamp(info.hour_start).to_pydatetime()
            records = records.loc[records.pub_time.ge(start) & records.pub_time.lt(start + timedelta(hours=1))]
        tables.append(records.assign(case=kind))
    # 避免把 1–3 秒成串突发（也可命中 ±2 秒带）当作精确定时的展示案例。
    add("fixed_step", active.loc[active.step_s.ge(10 * STEP_TOLERANCE) & active.step_fraction.ge(.8)
                                & active.step_run.ge(MIN_GAPS)], ["step_run", "step_hits", "step_fraction"])
    add("hour_burst", active, ["hour_n", "hour_fraction"])
    add("body_reuse", active.loc[active.body_n.ge(5)], ["body_reuse", "body_n"])
    add("duration_reuse", active.loc[active.duration_n.ge(5)], ["duration_weighted", "duration_n"])
    add("if_priority", active, ["if_percentile", "n_times"])
    high = interactions.loc[interactions.high_share.fillna(False) & interactions.over_bin_upper.fillna(False)]
    if len(high):
        top = high.sort_values(["share_tail", "shares", "excel_row"], ascending=[True, False, True]).iloc[0]
        tables.append(posts.loc[posts.excel_row.eq(top.excel_row)].assign(case="high_share"))
    evidence = pd.concat(tables).sort_values(["case", "pub_time", "excel_row"])
    columns = ["case", "excel_row", "account_id", "pub_time", "body", "duration_s", "likes", "shares"]
    return evidence[columns]


def run(input_dir: Path, output: Path) -> dict:
    from .anomaly_figures import figures

    src = input_dir / "01_posts_clean.parquet"
    manifest = json.loads((input_dir / "manifest.json").read_text("utf-8"))
    posts = pd.read_parquet(src)
    if (len(posts), posts.account_id.nunique()) != (manifest["kept_rows"], manifest["accounts"]):
        raise ValueError("底表规模与 foundation/manifest.json 不一致")
    it = post_metrics(posts)
    acc = prioritize(account_metrics(posts, it))
    cells, matched = match_clock(acc)
    evidence = case_rows(posts, it, acc)
    output.mkdir(parents=True, exist_ok=True)
    it.to_parquet(output / "02_post_anomalies.parquet", index=False)
    acc.reset_index().to_parquet(output / "02_account_anomalies.parquet", index=False)
    evidence.to_parquet(output / "case_rows.parquet", index=False)
    cells.to_csv(output / "clock_cells.csv", index=False)
    matched.to_csv(output / "clock_matched.csv", index=False)
    figures(it, acc, matched, evidence, output)
    summary = {
        "workbook_sha256": manifest["workbook_sha256"], "posts_parquet_sha256": sha256_file(src),
        "seed": SEED, "trees": 200, "min_times": MIN_TIMES, "min_session_gaps": MIN_GAPS,
        "step_tolerance_s": STEP_TOLERANCE, "posts": len(it), "accounts": len(acc),
        "scored": int(acc.if_percentile.notna().sum()), "step_estimable": int(acc.step_fraction.notna().sum()),
        "uncapped": int(it.bin_lower.notna().sum()), "high_share": int(it.high_share.sum()),
        "over_bin_upper": int(it.over_bin_upper.sum()), "both_share_flags": int((it.high_share & it.over_bin_upper).sum()),
        "high_share_exact": int(it.high_share_exact.sum()), "high_both_binnings": int((it.high_share & it.high_share_exact).sum()),
    }
    (output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--output", type=Path, default=OUTPUTS_DIR / "anomaly")
    args = parser.parse_args()
    print(json.dumps(run(args.input_dir, args.output), indent=2))


if __name__ == "__main__":
    main()
