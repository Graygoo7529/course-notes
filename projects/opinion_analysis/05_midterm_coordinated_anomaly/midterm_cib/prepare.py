"""从只读工作簿生成全样本底表、去重映射、可用量表和多标签核读清单；不访问网络。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_SHEET, DEFAULT_WORKBOOK, DISPLAY_CAP, EXPECTED_COLUMNS, OUTPUTS_DIR,
    RECORD_DEDUP_FIELDS, SEED, sha256_file,
)
from .texts import AXES, describe, normalize

DEFAULT_OUT = OUTPUTS_DIR / "foundation"


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if tuple(raw.columns) != EXPECTED_COLUMNS or raw.empty:
        raise ValueError("需要约定的七列及至少一条记录")
    raw = raw.reset_index(drop=True).assign(excel_row=np.arange(2, len(raw) + 2))
    keys = list(RECORD_DEDUP_FIELDS)
    kept = raw.drop_duplicates(keys, keep="first").copy()
    mapping = raw.merge(kept[keys + ["excel_row"]], on=keys, suffixes=("", "_kept"),
                        how="left", validate="many_to_one")[["excel_row", "excel_row_kept"]]
    posts = pd.DataFrame({"excel_row": kept["excel_row"]})
    if kept["帐号昵称"].isna().any() or kept["帐号昵称"].eq("").any():
        raise ValueError("存在空昵称，请先确定账号代理规则")
    accounts = pd.factorize(kept["帐号昵称"], sort=False)[0]
    posts["account_id"] = [f"U{i+1:05d}" for i in accounts]
    posts["pub_time"] = pd.to_datetime(kept["发表时间"], format="%Y-%m-%d %H:%M:%S", errors="raise")
    if posts["pub_time"].isna().any():
        raise ValueError("时间缺失")
    posts["sec_of_min"] = posts["pub_time"].dt.second
    for col, source in (("likes", "点赞量"), ("shares", "分享量"), ("duration_s", "视频时长(秒)")):
        numeric = pd.to_numeric(kept[source], errors="raise")
        if not np.isfinite(numeric).all() or not (numeric.ge(0) & numeric.mod(1).eq(0)).all():
            raise ValueError(f"{source} 含缺失、负值或非整数")
        posts[col] = numeric.astype("int64")
    posts["likes_at_cap"] = posts["likes"].eq(DISPLAY_CAP)
    posts["shares_at_cap"] = posts["shares"].eq(DISPLAY_CAP)
    posts["same_second_multi"] = kept.duplicated(["帐号昵称", "发表时间"], keep=False)
    posts["possible_snapshot"] = kept.duplicated(["帐号昵称", "发表时间", "简介", "视频时长(秒)"], keep=False)
    posts["description_missing"] = kept["简介"].isna() | kept["简介"].eq("")
    full = kept["简介"].fillna("").map(normalize)
    texts = pd.DataFrame.from_records([describe(t) for t in full.unique()])
    lookup = texts.set_index("full_text")
    posts["text_id"] = full.map(lookup["text_id"])
    for field in ("text_mode", "body", "tag_seq", "ambiguous_tag"):
        posts[field] = full.map(lookup[field])
    hits = texts[[f"anchor_{a}" for a in AXES]].ne("")
    texts["anchor_pattern"] = [
        "+".join(a for a, hit in zip(AXES, row, strict=True) if hit) or "no_anchor"
        for row in hits.itertuples(index=False, name=None)
    ]
    texts.loc[texts["text_mode"].eq("empty"), "anchor_pattern"] = "unreadable"
    posts["anchor_pattern"] = posts["text_id"].map(texts.set_index("text_id")["anchor_pattern"])
    freq = posts.groupby("text_id").agg(posts=("excel_row", "size"), accounts=("account_id", "nunique"))
    return posts, texts.join(freq, on="text_id", validate="one_to_one"), mapping


def review_sheet(posts: pd.DataFrame, texts: pd.DataFrame) -> pd.DataFrame:
    """先按帖子随机抽样；另抽不重复的组合及无锚点文本，不用于估计占比。"""
    random_posts = posts.sample(n=min(120, len(posts)), random_state=SEED)
    random_ids = random_posts[["excel_row", "text_id"]].assign(sample="random_posts")
    candidates = texts.loc[~texts["text_id"].isin(random_ids["text_id"])].copy()
    candidates["stratum"] = candidates["anchor_pattern"].where(
        ~candidates["anchor_pattern"].eq("no_anchor"), candidates["text_mode"] + "_no_anchor")
    candidates.loc[candidates["mentions_death"] & candidates["anchor_mourning"].eq(""), "stratum"] = "death_context"
    boundary = candidates.sample(frac=1, random_state=SEED).groupby("stratum", sort=False).head(12).copy()
    boundary["excel_row"] = boundary["text_id"].map(posts.groupby("text_id")["excel_row"].min())
    boundary["sample"] = "coverage_texts"
    rows = pd.concat([random_ids, boundary[random_ids.columns]], ignore_index=True)
    rows = rows.merge(texts[["text_id", "full_text"]], on="text_id", validate="many_to_one")
    # CSV 可能由电子表格程序打开；原文不变，只给导出的公式样字符串加文字前缀。
    dangerous = rows["full_text"].str.startswith(("=", "+", "-", "@"))
    rows.loc[dangerous, "full_text"] = "'" + rows.loc[dangerous, "full_text"]
    for axis in AXES:
        rows[f"review_{axis}"] = ""
    return rows  # 不向核读者显示命中词或预测


def summarize(posts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    mode = posts["text_mode"]
    n = posts.groupby("account_id")["excel_row"].transform("size")
    eligible = {
        "publication_time": pd.Series(True, index=posts.index),
        "readable_body": mode.isin(["short_slogan", "narrative"]),
        "narrative_body_10plus": mode.eq("narrative"),
        "ordered_tags_3plus": posts["tag_seq"].str.len().ge(3) & ~posts["ambiguous_tag"],
        "positive_duration": posts["duration_s"].gt(0),
        "interactions_both_uncapped": ~(posts["likes_at_cap"] | posts["shares_at_cap"]),
        "account_5plus_posts": n.ge(5), "account_10plus_posts": n.ge(10),
    }
    coverage = pd.DataFrame([{"use": name, "posts": int(mask.sum()),
                              "accounts": posts.loc[mask, "account_id"].nunique()}
                             for name, mask in eligible.items()])
    daily = (posts.assign(day=posts["pub_time"].dt.date)
             .groupby(["day", "text_mode", "anchor_pattern"], as_index=False)
             .agg(posts=("excel_row", "size")))
    return coverage, daily


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=DEFAULT_WORKBOOK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    raw = pd.read_excel(args.workbook, sheet_name=DEFAULT_SHEET, keep_default_na=False)
    posts, texts, mapping = prepare(raw)
    coverage, daily = summarize(posts)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("01_posts_clean", posts), ("01_unique_texts", texts), ("01_row_map", mapping)):
        frame.to_parquet(args.output / f"{name}.parquet", index=False)
    for name, frame in (("coverage", coverage), ("daily", daily), ("review_template", review_sheet(posts, texts))):
        frame.to_csv(args.output / f"{name}.csv", index=False, encoding="utf-8-sig")
    summary = {
        "schema": 1, "workbook_sha256": sha256_file(args.workbook), "sheet": DEFAULT_SHEET,
        "raw_rows": len(raw), "kept_rows": len(posts), "accounts": posts["account_id"].nunique(),
        "normalized_texts_including_empty": len(texts),
        "same_second_multi_rows": int(posts["same_second_multi"].sum()),
        "possible_snapshot_rows": int(posts["possible_snapshot"].sum()),
        "ambiguous_tag_rows": int(posts["ambiguous_tag"].sum()),
        "description_missing": int(posts["description_missing"].sum()), "text_modes": posts["text_mode"].value_counts().to_dict(),
        "anchor_patterns": posts["anchor_pattern"].value_counts().to_dict(),
    }
    payload = json.dumps(summary, ensure_ascii=False, indent=2)
    (args.output / "manifest.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
