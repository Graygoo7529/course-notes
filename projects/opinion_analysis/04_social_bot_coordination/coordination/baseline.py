"""在一个新的本地运行目录内生成两条分支的覆盖量、行为画像和证据表。"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import tomllib

import pandas as pd

from .audit import DEFAULT_INPUT, PROJECT, SHEET, TEXT, read_workbook, workbook_hash
from .behavior import cluster, features
from .events import build_graph
from .posts import prepare, select_accounts


def run(path: Path, out: Path, cfg: dict) -> dict:
    if any(m <= 0 for m in cfg["windows_minutes"]) or len(set(cfg["windows_minutes"])) < 2:
        raise ValueError("请至少提供两个不同的正时间窗口（分钟）。")
    if cfg["min_shared_templates"] < 2:
        raise ValueError("重复共同发布至少需要两种模板。")
    raw = read_workbook(path)
    posts, ids = prepare(raw, cfg["min_body_chars"])
    out.mkdir(parents=True, exist_ok=False)
    coverage = [("raw", len(raw), ids.nunique())]

    def count(stage, df):
        coverage.append((stage, len(df), df["account"].nunique()))

    count("deduplicated", posts)
    for label in ("related", "unrelated", "unknown"):
        count(f"relevance:{label}", posts.loc[posts["relevance"] == label])
    related = posts.loc[posts["relevance"] == "related"]
    valid = related.loc[related["time"].notna() & related["account"].notna()]
    count("related_valid_time_and_account", valid)
    eligible, thresholds = select_accounts(valid, cfg)
    behavior = valid.loc[valid["account"].isin(eligible)]
    count("branch:behavior", behavior)
    graph_rows = valid.loc[valid["comparable"]].copy()
    count("branch:graph_input", graph_rows)

    # 通过唯一正文映射回原始行；同一运行的所有窗口共享同一套模板 ID。
    bodies = sorted(graph_rows["body"].unique())
    lookup = {body: f"T{i:05d}" for i, body in enumerate(bodies, 1)}
    graph_rows["template"] = graph_rows["body"].map(lookup)
    posts["template"] = graph_rows["template"].reindex(posts.index)
    posts.to_parquet(out / "posts.parquet", index=False)
    posts.groupby(["relevance", "reason"]).agg(
        rows=("excel_row", "size"), accounts=("account", "nunique")
    ).to_csv(out / "relevance_reasons.csv")

    # 每个日期 × 正文长度 × 规则理由取一例供本地核读，不把它当准确率样本。
    review = posts[["excel_row", "time", TEXT, "tags", "body", "body_chars", "reason"]].copy()
    review["date"] = review["time"].dt.date.astype(str)
    review["length_band"] = pd.cut(review["body_chars"], [-1, 0, 14, 60, float("inf")])
    review = review.sample(frac=1, random_state=cfg["seed"]).drop_duplicates(
        subset=["date", "length_band", "reason"])
    review.drop(columns="length_band").to_json(out / "relevance_review.jsonl", orient="records",
                                              lines=True, date_format="iso", force_ascii=False)

    table = features(behavior)
    clustering = cluster(table, cfg, out)
    table.to_parquet(out / "account_features.parquet", index=False)
    graphs, pairs = {}, {}
    for minutes in cfg["windows_minutes"]:
        stats, repeated = build_graph(graph_rows, minutes, cfg, out / f"w{minutes}")
        graphs[minutes], pairs[minutes] = stats, repeated
        coverage.extend([
            (f"w{minutes}:joint_event_members", stats["event_member_records"],
             stats["event_members_unique_accounts"]),
            (f"w{minutes}:repeat_pair_witness_rows", stats["repeat_witness_records"],
             stats["repeat_nodes"]),
        ])
    pd.DataFrame.from_records(coverage, columns=["scope", "rows", "accounts"]).to_csv(
        out / "coverage.csv", index=False)
    report = {
        "input_sha256": workbook_hash(path), "sheet": SHEET, "config": cfg,
        "lock_sha256": workbook_hash(PROJECT / "uv.lock"),
        "thresholds": thresholds, "clusters": clustering, "graphs": graphs,
        "repeat_pairs_in_all_windows": len(set.intersection(*pairs.values())),
    }
    (out / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--config", type=Path, default=PROJECT / "baseline.toml")
    parser.add_argument("--output", type=Path, help="新目录，不覆盖既有结果")
    args = parser.parse_args()
    out = args.output or PROJECT / "outputs/baseline" / datetime.now().strftime("%Y%m%d-%H%M%S")
    try:
        run(args.input, out, tomllib.loads(args.config.read_text(encoding="utf-8")))
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(out)


if __name__ == "__main__":
    main()
