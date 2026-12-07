"""第 4 步：个体与群体角色汇合、反转原行核查、三集合 Jev 内容对比与 19 天周期分析。"""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from math import sqrt
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from .config import OUTPUTS_DIR, SEED, mask_identifiers, sha256_file, sha256_json
from .models import ECOLOGY_QUESTIONS, JEV_HOST, JEV_MODEL, JevClient
from .prepare import DEFAULT_OUT
from .texts import AXES

DEFAULT_ANOMALY_DIR = OUTPUTS_DIR / "anomaly"
DEFAULT_COORD_DIR = OUTPUTS_DIR / "coordination"
DEFAULT_SYNTHESIS_DIR = OUTPUTS_DIR / "synthesis"
RANDOM_BASELINE_N = 240

ECOLOGY_CONTROLS: list[tuple[str, dict[str, str]]] = [
    (
        "今天缅怀宗庆后先生，讲讲他当年的创业故事。本店纪念笔记本在购物车，点开领券下单。",
        {"controversy": "absent", "mourning": "present", "commerce": "present"},
    ),
    (
        "周末去公园跑了五公里，沿河的柳树发芽了。",
        {"controversy": "absent", "mourning": "absent", "commerce": "absent"},
    ),
    (
        "#今日话题",
        {"controversy": "unclear", "mourning": "unclear", "commerce": "unclear"},
    ),
    (
        "多家超市把农夫山泉下架了，评论区都在对比娃哈哈和农夫山泉的包装争议。",
        {"controversy": "present", "mourning": "absent", "commerce": "absent"},
    ),
]


def write_json(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def wilson_ci_pct(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """计算二项比例的 95% Wilson 分数区间（返回百分比）。"""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (max(0.0, 100.0 * (center - half)), min(100.0, 100.0 * (center + half)))


def verify_upstream(
    foundation_dir: Path,
    anomaly_dir: Path,
    coord_dir: Path,
    jev_dir: Path,
) -> dict[str, str]:
    """严格核验上游第 1/2/3A/3B 步产物指纹一致性。"""
    posts_path = foundation_dir / "01_posts_clean.parquet"
    texts_path = foundation_dir / "01_unique_texts.parquet"
    post_anom_path = anomaly_dir / "02_post_anomalies.parquet"
    acc_anom_path = anomaly_dir / "02_account_anomalies.parquet"
    lit_edges_path = coord_dir / "03_validated_edges.parquet"
    jev_edges_path = jev_dir / "03_validated_edges.parquet"
    opp_path = jev_dir / "03_opposite_or_diff_fact.parquet"

    f_meta = json.loads((foundation_dir / "manifest.json").read_text("utf-8"))
    a_meta = json.loads((anomaly_dir / "manifest.json").read_text("utf-8"))
    c_meta = json.loads((coord_dir / "manifest.json").read_text("utf-8"))
    j_meta = json.loads((jev_dir / "manifest.json").read_text("utf-8"))

    posts_sha = sha256_file(posts_path)
    acc_anom_sha = sha256_file(acc_anom_path)
    lit_edges_sha = sha256_file(lit_edges_path)

    if (
        a_meta.get("workbook_sha256") != f_meta.get("workbook_sha256")
        or a_meta.get("posts_parquet_sha256") != posts_sha
        or c_meta.get("source_sha256") != posts_sha
        or c_meta.get("anomaly_sha256") != acc_anom_sha
        or j_meta.get("source_sha256") != posts_sha
        or j_meta.get("anomaly_sha256") != acc_anom_sha
        or j_meta.get("baseline_edges_sha256") != lit_edges_sha
    ):
        raise ValueError("上游 foundation / anomaly / coordination / jev_merged 数据指纹不一致，拒绝合成")

    return {
        "workbook_sha256": str(f_meta["workbook_sha256"]),
        "posts_sha256": posts_sha,
        "unique_texts_sha256": sha256_file(texts_path),
        "post_anomalies_sha256": sha256_file(post_anom_path),
        "account_anomalies_sha256": acc_anom_sha,
        "literal_edges_sha256": lit_edges_sha,
        "jev095_edges_sha256": sha256_file(jev_edges_path),
        "opposite_pairs_sha256": sha256_file(opp_path),
    }


def _coord_account_metrics(
    account_ids: pd.Index,
    edges: pd.DataFrame,
    prefix: str,
) -> pd.DataFrame:
    """从指定口径边表提取每个账号在 60m 主图中的显著协同指标与 30m 稳健标记。"""
    sig60 = edges.loc[edges["window_min"].eq(60) & edges["significant"]].copy()
    sig30 = edges.loc[edges["window_min"].eq(30) & edges["significant"]]
    in_30m = set(sig30["u"]).union(sig30["v"])

    out = pd.DataFrame(index=account_ids)
    out[f"{prefix}_sig_partners"] = 0
    out[f"{prefix}_cross_text_partners"] = 0
    out[f"{prefix}_loop_only_partners"] = 0
    out[f"{prefix}_co_events_sum"] = 0
    out[f"{prefix}_max_partner_texts"] = 0
    out[f"{prefix}_min_q_main"] = np.nan
    out[f"{prefix}_component_id"] = 0
    out[f"{prefix}_component_size"] = 0
    out[f"{prefix}_lead_events"] = 0
    out[f"{prefix}_lag_events"] = 0
    out[f"{prefix}_tie_events"] = 0
    out[f"{prefix}_net_lead_ratio"] = np.nan
    out[f"{prefix}_in_30m_sig"] = account_ids.isin(in_30m)

    if sig60.empty:
        return out

    graph = nx.from_pandas_edgelist(sig60, "u", "v")
    comps = sorted(nx.connected_components(graph), key=lambda g: (-len(g), sorted(g)))
    comp_id_map: dict[str, int] = {}
    comp_size_map: dict[str, int] = {}
    for idx, nodes in enumerate(comps, start=1):
        for acc in nodes:
            comp_id_map[str(acc)] = idx
            comp_size_map[str(acc)] = len(nodes)

    left = pd.DataFrame(
        {
            "account_id": sig60["u"],
            "is_cross": sig60["distinct_texts"].ge(2).astype(int),
            "is_loop": sig60["distinct_texts"].eq(1).astype(int),
            "co_events": sig60["co_events"],
            "distinct_texts": sig60["distinct_texts"],
            "q_main": sig60["q_main"],
            "lead": sig60["u_first"],
            "lag": sig60["v_first"],
            "ties": sig60["ties"],
        }
    )
    right = pd.DataFrame(
        {
            "account_id": sig60["v"],
            "is_cross": sig60["distinct_texts"].ge(2).astype(int),
            "is_loop": sig60["distinct_texts"].eq(1).astype(int),
            "co_events": sig60["co_events"],
            "distinct_texts": sig60["distinct_texts"],
            "q_main": sig60["q_main"],
            "lead": sig60["v_first"],
            "lag": sig60["u_first"],
            "ties": sig60["ties"],
        }
    )
    inc = pd.concat([left, right], ignore_index=True)
    agg = inc.groupby("account_id").agg(
        sig_partners=("co_events", "size"),
        cross_text_partners=("is_cross", "sum"),
        loop_only_partners=("is_loop", "sum"),
        co_events_sum=("co_events", "sum"),
        max_partner_texts=("distinct_texts", "max"),
        min_q_main=("q_main", "min"),
        lead_events=("lead", "sum"),
        lag_events=("lag", "sum"),
        tie_events=("ties", "sum"),
    )
    total_ord = agg["lead_events"] + agg["lag_events"] + agg["tie_events"]
    agg["net_lead_ratio"] = np.where(
        total_ord > 0,
        (agg["lead_events"] - agg["lag_events"]) / total_ord,
        np.nan,
    )

    idx_present = agg.index
    for col in (
        "sig_partners",
        "cross_text_partners",
        "loop_only_partners",
        "co_events_sum",
        "max_partner_texts",
        "min_q_main",
        "lead_events",
        "lag_events",
        "tie_events",
        "net_lead_ratio",
    ):
        out.loc[idx_present, f"{prefix}_{col}"] = agg[col]
    out.loc[idx_present, f"{prefix}_component_id"] = [comp_id_map[str(a)] for a in idx_present]
    out.loc[idx_present, f"{prefix}_component_size"] = [comp_size_map[str(a)] for a in idx_present]
    return out


def _assign_role(eligible: pd.Series, if_pct: pd.Series, sig_partners: pd.Series) -> pd.Series:
    """严格区分未评分侧栏与已评分高低分位，绝不将未评分混入低异常象限。"""
    coord = sig_partners.gt(0)
    high_if = eligible & if_pct.ge(95.0)
    role = pd.Series("baseline_other", index=eligible.index, dtype="object")
    role.loc[high_if & ~coord] = "high_if_uncoord"
    role.loc[~eligible & coord] = "unscored_coord"
    role.loc[eligible & ~high_if & coord] = "lower_if_coord"
    role.loc[high_if & coord] = "high_if_coord"
    return role


def build_role_synthesis(
    accounts: pd.DataFrame,
    post_anom: pd.DataFrame,
    lit_edges: pd.DataFrame,
    jev_edges: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """合并全库 56,663 个昵称的个体异常与双口径协同画像，并输出无混淆分母对照表。"""
    if not accounts["account_id"].is_unique:
        raise ValueError("02_account_anomalies 存在重复 account_id")
    if accounts.loc[~accounts["eligible"], "if_percentile"].notna().any():
        raise ValueError("未满 5 个时刻的未评分账号不应带有 if_percentile")
    if accounts.loc[accounts["eligible"], "if_percentile"].isna().any():
        raise ValueError("满足评分条件的账号缺少 if_percentile")

    base = accounts.set_index("account_id").copy()
    hs_counts = (
        post_anom.loc[post_anom["high_share"].fillna(False)]
        .groupby("account_id")["excel_row"]
        .size()
    )
    base["high_share_posts"] = base.index.map(hs_counts).fillna(0).astype("int64")

    if_band = pd.Series("unscored", index=base.index, dtype="object")
    el = base["eligible"]
    if_band.loc[el & base["if_percentile"].lt(50.0)] = "if_lt_50"
    if_band.loc[el & base["if_percentile"].ge(50.0) & base["if_percentile"].lt(95.0)] = "if_50_to_95"
    if_band.loc[el & base["if_percentile"].ge(95.0)] = "if_ge_95"
    base["if_band"] = if_band

    lit_m = _coord_account_metrics(base.index, lit_edges, "lit")
    jev_m = _coord_account_metrics(base.index, jev_edges, "jev")
    merged = pd.concat([base, lit_m, jev_m], axis=1)

    merged["lit_role"] = _assign_role(merged["eligible"], merged["if_percentile"], merged["lit_sig_partners"])
    merged["jev_role"] = _assign_role(merged["eligible"], merged["if_percentile"], merged["jev_sig_partners"])
    merged["gained_in_jev095"] = merged["lit_sig_partners"].eq(0) & merged["jev_sig_partners"].gt(0)
    merged["lost_in_jev095"] = merged["lit_sig_partners"].gt(0) & merged["jev_sig_partners"].eq(0)

    summary_rows: list[dict[str, Any]] = []
    band_specs = [
        ("unscored", merged["if_band"].eq("unscored")),
        ("if_lt_50", merged["if_band"].eq("if_lt_50")),
        ("if_50_to_95", merged["if_band"].eq("if_50_to_95")),
        ("if_ge_95", merged["if_band"].eq("if_ge_95")),
        ("ALL_SCORED", merged["eligible"]),
        ("ALL_ACCOUNTS", pd.Series(True, index=merged.index)),
    ]
    for scope_name, prefix in (("literal_60m", "lit"), ("jev095_60m", "jev")):
        total_sig = int(merged[f"{prefix}_sig_partners"].gt(0).sum())
        for band_name, mask in band_specs:
            sub = merged.loc[mask]
            n_total = int(len(sub))
            n_coord = int(sub[f"{prefix}_sig_partners"].gt(0).sum())
            n_cross = int(sub[f"{prefix}_cross_text_partners"].gt(0).sum())
            n_loop = n_coord - n_cross
            summary_rows.append(
                {
                    "scope": scope_name,
                    "if_band": band_name,
                    "total_accounts": n_total,
                    "coord_accounts": n_coord,
                    "coord_cross_text": n_cross,
                    "coord_loop_only": n_loop,
                    "uncoord_accounts": n_total - n_coord,
                    "coord_share_of_sig_pct": (100.0 * n_coord / total_sig) if total_sig else 0.0,
                    "coord_rate_within_band_pct": (100.0 * n_coord / n_total) if n_total else 0.0,
                }
            )

    return merged.reset_index(), pd.DataFrame.from_records(summary_rows)


def audit_reversals(
    posts: pd.DataFrame,
    opposite_df: pd.DataFrame,
    lit_edges: pd.DataFrame,
    jev_edges: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """回查 3B 检出的同场景品牌/立场反转对是否出现在同一昵称或显著协同对两端。"""
    if opposite_df["reversal_label"].isna().any():
        raise ValueError("03_opposite_or_diff_fact 存在未完成反转细分的记录")

    nar = posts.loc[posts["text_mode"].eq("narrative")].copy()
    nar["body_id"] = nar["body"].map(sha256_json)
    by_body = {bid: grp.sort_values(["pub_time", "excel_row"]) for bid, grp in nar.groupby("body_id")}

    def sig_pair_set(edges: pd.DataFrame, w: int) -> set[tuple[str, str]]:
        sub = edges.loc[edges["window_min"].eq(w) & edges["significant"]]
        return {(min(str(u), str(v)), max(str(u), str(v))) for u, v in zip(sub["u"], sub["v"], strict=True)}

    lit60 = sig_pair_set(lit_edges, 60)
    lit30 = sig_pair_set(lit_edges, 30)
    jev60 = sig_pair_set(jev_edges, 60)
    jev30 = sig_pair_set(jev_edges, 30)

    reversals = opposite_df.loc[opposite_df["reversal_label"].eq("brand_or_stance_reversal")].copy()
    audit_rows: list[dict[str, Any]] = []
    witness_rows: list[dict[str, Any]] = []

    for row in reversals.itertuples(index=False):
        pa = by_body.get(str(row.a), nar.iloc[0:0])
        pb = by_body.get(str(row.b), nar.iloc[0:0])
        accs_a = set(pa["account_id"])
        accs_b = set(pb["account_id"])
        same_accs = sorted(accs_a & accs_b)

        pair_hits_lit60: set[tuple[str, str]] = set()
        pair_hits_lit30: set[tuple[str, str]] = set()
        pair_hits_jev60: set[tuple[str, str]] = set()
        pair_hits_jev30: set[tuple[str, str]] = set()

        text_a_masked = mask_identifiers(str(pa["body"].iloc[0])) if len(pa) else ""
        text_b_masked = mask_identifiers(str(pb["body"].iloc[0])) if len(pb) else ""

        for ra in pa.itertuples(index=False):
            for rb in pb.itertuples(index=False):
                ua, ub = str(ra.account_id), str(rb.account_id)
                is_same = ua == ub
                key = (min(ua, ub), max(ua, ub))
                h_l60 = (not is_same) and (key in lit60)
                h_l30 = (not is_same) and (key in lit30)
                h_j60 = (not is_same) and (key in jev60)
                h_j30 = (not is_same) and (key in jev30)
                if h_l60:
                    pair_hits_lit60.add(key)
                if h_l30:
                    pair_hits_lit30.add(key)
                if h_j60:
                    pair_hits_jev60.add(key)
                if h_j30:
                    pair_hits_jev30.add(key)
                if is_same or h_l60 or h_l30 or h_j60 or h_j30:
                    lag_s = abs((pd.Timestamp(rb.pub_time) - pd.Timestamp(ra.pub_time)).total_seconds())
                    dur_a, dur_b = int(ra.duration_s), int(rb.duration_s)
                    witness_rows.append(
                        {
                            "pair_id": str(row.pair_id),
                            "match_kind": "same_account" if is_same else "coord_edge",
                            "cosine": float(row.cosine),
                            "prob_brand_or_stance_reversal": float(row.prob_brand_or_stance_reversal),
                            "account_a": ua,
                            "excel_row_a": int(ra.excel_row),
                            "pub_time_a": pd.Timestamp(ra.pub_time),
                            "duration_s_a": dur_a,
                            "account_b": ub,
                            "excel_row_b": int(rb.excel_row),
                            "pub_time_b": pd.Timestamp(rb.pub_time),
                            "duration_s_b": dur_b,
                            "abs_lag_s": float(lag_s),
                            "same_duration_nonzero": dur_a > 0 and dur_a == dur_b,
                            "in_lit60": h_l60,
                            "in_lit30": h_l30,
                            "in_jev60": h_j60,
                            "in_jev30": h_j30,
                            "masked_body_a": text_a_masked,
                            "masked_body_b": text_b_masked,
                        }
                    )

        audit_rows.append(
            {
                "pair_id": str(row.pair_id),
                "body_id_a": str(row.a),
                "body_id_b": str(row.b),
                "cosine": float(row.cosine),
                "prob_opposite_or_diff_fact": float(row.prob_opposite_or_diff_fact),
                "prob_brand_or_stance_reversal": float(row.prob_brand_or_stance_reversal),
                "n_posts_a": int(len(pa)),
                "n_accounts_a": len(accs_a),
                "n_posts_b": int(len(pb)),
                "n_accounts_b": len(accs_b),
                "same_account_count": len(same_accs),
                "lit60_sig_pair_count": len(pair_hits_lit60),
                "lit30_sig_pair_count": len(pair_hits_lit30),
                "jev60_sig_pair_count": len(pair_hits_jev60),
                "jev30_sig_pair_count": len(pair_hits_jev30),
                "masked_body_a": text_a_masked,
                "masked_body_b": text_b_masked,
            }
        )

    audit_cols = [
        "pair_id",
        "body_id_a",
        "body_id_b",
        "cosine",
        "prob_opposite_or_diff_fact",
        "prob_brand_or_stance_reversal",
        "n_posts_a",
        "n_accounts_a",
        "n_posts_b",
        "n_accounts_b",
        "same_account_count",
        "lit60_sig_pair_count",
        "lit30_sig_pair_count",
        "jev60_sig_pair_count",
        "jev30_sig_pair_count",
        "masked_body_a",
        "masked_body_b",
    ]
    witness_cols = [
        "pair_id",
        "match_kind",
        "cosine",
        "prob_brand_or_stance_reversal",
        "account_a",
        "excel_row_a",
        "pub_time_a",
        "duration_s_a",
        "account_b",
        "excel_row_b",
        "pub_time_b",
        "duration_s_b",
        "abs_lag_s",
        "same_duration_nonzero",
        "in_lit60",
        "in_lit30",
        "in_jev60",
        "in_jev30",
        "masked_body_a",
        "masked_body_b",
    ]
    return (
        pd.DataFrame.from_records(audit_rows, columns=audit_cols),
        pd.DataFrame.from_records(witness_rows, columns=witness_cols),
    )


def coord_event_row_sets(
    events: pd.DataFrame,
    members: pd.DataFrame,
    edges: pd.DataFrame,
    window_min: int = 60,
) -> tuple[set[int], set[int]]:
    """返回 (显著边同场共现见证帖集合, 显著节点参与的全部多人事件帖集合)。"""
    sig_edges = edges.loc[edges["window_min"].eq(window_min) & edges["significant"]]
    sig_pairs = {(min(str(u), str(v)), max(str(u), str(v))) for u, v in zip(sig_edges["u"], sig_edges["v"], strict=True)}
    sig_nodes = {u for pair in sig_pairs for u in pair}

    multi_ids = set(events.loc[events["window_min"].eq(window_min) & events["n_accounts"].ge(2), "event_id"])
    mem_sub = members.loc[members["window_min"].eq(window_min) & members["event_id"].isin(multi_ids)]

    node_event_rows = {int(r) for r in mem_sub.loc[mem_sub["account_id"].isin(sig_nodes), "excel_row"]}
    witness_rows: set[int] = set()
    for _, grp in mem_sub.groupby("event_id"):
        accs = sorted(grp["account_id"].astype(str).unique())
        matched_accs: set[str] = set()
        for u, v in combinations(accs, 2):
            if (u, v) in sig_pairs:
                matched_accs.add(u)
                matched_accs.add(v)
        if matched_accs:
            witness_rows.update(int(r) for r in grp.loc[grp["account_id"].isin(matched_accs), "excel_row"])
    return witness_rows, node_event_rows


def classify_ecology_texts(
    unique_texts: pd.DataFrame,
    target_text_ids: set[str],
    out_dir: Path,
    allow_network: bool,
    client: JevClient | None = None,
) -> pd.DataFrame:
    """对目标集合并集中的唯一可读全文执行 Jev 三轴协议分类（支持断点缓存与离线重放）。"""
    jev = client or JevClient()
    ctrl_inputs = [text for text, _ in ECOLOGY_CONTROLS]
    ctrl_res, _ = jev.decide_many(ctrl_inputs, ECOLOGY_QUESTIONS, allow_network=allow_network, max_workers=2)
    ctrl_records = []
    for (text, expected), res in zip(ECOLOGY_CONTROLS, ctrl_res, strict=True):
        observed = {axis: res["answers"][axis]["choice"] for axis in AXES}
        ctrl_records.append({"text": text, "expected": expected, "observed": observed})
    write_json(out_dir / "ecology_controls.json", ctrl_records)
    if any(rec["expected"] != rec["observed"] for rec in ctrl_records):
        raise ValueError("Jev ECOLOGY_QUESTIONS 合成门控对照未通过，停止分类真实样本")

    sub = unique_texts.loc[unique_texts["text_id"].isin(target_text_ids)].sort_values("text_id").copy()
    readable_mask = ~sub["text_mode"].eq("empty")
    readable_texts = sub.loc[readable_mask, "full_text"].tolist()

    failure: str | None = None
    answers_list: list[dict[str, Any]] = []
    total_readable = len(readable_texts)
    for start in range(0, total_readable, 12):
        batch = readable_texts[start : start + 12]
        try:
            res, _ = jev.decide_many(
                batch,
                ECOLOGY_QUESTIONS,
                allow_network=allow_network and failure is None,
                max_workers=2,
            )
            answers_list.extend(r["answers"] for r in res)
            if (start // 12 + 1) % 10 == 0 or start + len(batch) == total_readable:
                print(f"[ecology] {len(answers_list)}/{total_readable} readable texts processed", flush=True)
            continue
        except ValueError as exc:
            failure = str(exc)
        except RuntimeError as exc:
            if "缓存缺少" not in str(exc):
                raise
        for item in batch:
            try:
                res, _ = jev.decide_many([item], ECOLOGY_QUESTIONS, allow_network=False)
                answers_list.append(res[0]["answers"])
            except RuntimeError as exc:
                if "缓存缺少" not in str(exc):
                    raise
                answers_list.append({})

    for axis in AXES:
        sub[f"jev_{axis}"] = pd.Series("unreadable", index=sub.index, dtype="object")
        sub.loc[readable_mask, f"jev_{axis}"] = None
        for opt in ("present", "absent", "unclear"):
            sub[f"prob_{axis}_{opt}"] = np.nan

    read_idx = sub.index[readable_mask]
    for axis in AXES:
        sub.loc[read_idx, f"jev_{axis}"] = [ans.get(axis, {}).get("choice") for ans in answers_list]
        for opt in ("present", "absent", "unclear"):
            sub.loc[read_idx, f"prob_{axis}_{opt}"] = [
                ans.get(axis, {}).get("probabilities", {}).get(opt, np.nan) for ans in answers_list
            ]

    export_cols = [
        "text_id",
        "text_mode",
        "body_chars",
        "ambiguous_tag",
        "mentions_death",
        "anchor_controversy",
        "anchor_mourning",
        "anchor_commerce",
        "anchor_pattern",
        "posts",
        "accounts",
        *(f"jev_{a}" for a in AXES),
        *(f"prob_{a}_{o}" for a in AXES for o in ("present", "absent", "unclear")),
    ]
    ledger = sub[export_cols].reset_index(drop=True)
    ledger.to_parquet(out_dir / "04_ecology_texts.parquet", index=False)

    pending = int(ledger.loc[~ledger["text_mode"].eq("empty"), [f"jev_{a}" for a in AXES]].isna().any(axis=1).sum())
    status = {
        "model": jev.model,
        "host": JEV_HOST,
        "questions_sha256": sha256_json(ECOLOGY_QUESTIONS),
        "total_target_texts": int(len(ledger)),
        "readable_target_texts": int(readable_mask.sum()),
        "empty_unreadable_texts": int((~readable_mask).sum()),
        "classified_readable": int(readable_mask.sum()) - pending,
        "pending_readable": pending,
        "stop_reason": failure,
    }
    write_json(out_dir / "ecology_status.json", status)
    if failure or pending > 0:
        raise RuntimeError(f"三轴生态分类未完成（pending={pending}, stop_reason={failure}）；已保存断点台账")

    # 完整性校验：所有可读记录必须在三轴各自满足概率归一且取值合法。
    valid_read = ledger.loc[~ledger["text_mode"].eq("empty")]
    for axis in AXES:
        probs = valid_read[[f"prob_{axis}_{o}" for o in ("present", "absent", "unclear")]].to_numpy(dtype=float)
        if (
            not valid_read[f"jev_{axis}"].isin(["present", "absent", "unclear"]).all()
            or not np.isfinite(probs).all()
            or np.any((probs < 0.0) | (probs > 1.0))
            or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
        ):
            raise ValueError(f"三轴生态分类轴 {axis} 存在非法类别或概率未归一")
    return ledger


def summarize_ecology_sets(
    posts: pd.DataFrame,
    unique_texts: pd.DataFrame,
    ecology_ledger: pd.DataFrame,
    row_sets: dict[str, set[int]],
) -> pd.DataFrame:
    """汇总各目标集合在全量帖子与纯叙事子口径下的三轴 Jev 分布及词面锚点对照。"""
    lex_lookup = unique_texts.set_index("text_id")[[f"anchor_{a}" for a in AXES]].ne("")
    jev_lookup = ecology_ledger.set_index("text_id")[[f"jev_{a}" for a in AXES]]
    joined = posts[["excel_row", "text_id", "text_mode", "body"]].join(jev_lookup, on="text_id").join(lex_lookup, on="text_id")

    records: list[dict[str, Any]] = []
    for subset_name, excel_rows in row_sets.items():
        sub_all = joined.loc[joined["excel_row"].isin(excel_rows)].copy()
        sub_all.loc[sub_all["text_mode"].eq("empty"), [f"jev_{a}" for a in AXES]] = "unreadable"

        for text_scope, frame in (
            ("all_posts", sub_all),
            ("narrative_only", sub_all.loc[sub_all["text_mode"].eq("narrative")]),
        ):
            n_posts = int(len(frame))
            texts = frame.drop_duplicates("text_id")
            n_texts = len(texts)
            for axis in AXES:
                col = frame[f"jev_{axis}"]
                if col.isna().any():
                    raise ValueError(f"集合 {subset_name} ({text_scope}) 存在未分类文本")
                c_present = int(col.eq("present").sum())
                c_absent = int(col.eq("absent").sum())
                c_unclear = int(col.eq("unclear").sum())
                c_unread = int(col.eq("unreadable").sum())
                if c_present + c_absent + c_unclear + c_unread != n_posts:
                    raise ValueError(f"集合 {subset_name} ({text_scope}) 在轴 {axis} 分母不闭合")
                # 随机基线按帖抽样；协同见证帖中的重复发稿不是独立抽样。
                lo, hi = wilson_ci_pct(c_present, n_posts) if subset_name == "random_baseline" and n_posts else (np.nan, np.nan)
                unique_present = int(texts[f"jev_{axis}"].eq("present").sum())
                # 对叙事帖做留一模板检查：按该轴阳性帖子数选正文（同数按正文排序），
                # 剔除它的所有发布，包括标签不同、因而全文判读可能不同的帖子。
                top_id = None
                remaining_n = remaining_present = None
                if text_scope == "narrative_only" and c_present:
                    top = frame.loc[col.eq("present")].groupby("body", sort=True).size().idxmax()
                    keep = frame["body"].ne(top)
                    top_id = sha256_json(top)
                    remaining_n = int(keep.sum())
                    remaining_present = int((keep & col.eq("present")).sum())
                lex_hits = int(frame[f"anchor_{axis}"].sum())
                records.append(
                    {
                        "subset": subset_name,
                        "text_scope": text_scope,
                        "axis": axis,
                        "n_posts": n_posts,
                        "n_unique_texts": n_texts,
                        "unique_present": unique_present,
                        "unique_present_pct": 100.0 * unique_present / n_texts if n_texts else np.nan,
                        "top_present_body_id": top_id,
                        "posts_without_top_body": remaining_n,
                        "present_without_top_body": remaining_present,
                        "present_without_top_body_pct": 100.0 * remaining_present / remaining_n
                        if remaining_n and remaining_present is not None else np.nan,
                        "present": c_present,
                        "absent": c_absent,
                        "unclear": c_unclear,
                        "unreadable": c_unread,
                        "present_pct": (100.0 * c_present / n_posts) if n_posts else 0.0,
                        "absent_pct": (100.0 * c_absent / n_posts) if n_posts else 0.0,
                        "unclear_pct": (100.0 * c_unclear / n_posts) if n_posts else 0.0,
                        "unreadable_pct": (100.0 * c_unread / n_posts) if n_posts else 0.0,
                        "present_ci95_low_pct": lo,
                        "present_ci95_high_pct": hi,
                        "lexical_anchor_hits": lex_hits,
                        "lexical_anchor_pct": (100.0 * lex_hits / n_posts) if n_posts else 0.0,
                    }
                )
    return pd.DataFrame.from_records(records)


def build_daily_dynamics(
    posts: pd.DataFrame,
    ecology_ledger: pd.DataFrame,
    row_sets: dict[str, set[int]],
) -> pd.DataFrame:
    """按发帖日分组；分享为采集快照中的累计数，分子与分母都仅排除分享触顶帖。"""
    jev_lookup = ecology_ledger.set_index("text_id")[[f"jev_{a}" for a in AXES]]
    df = posts[["excel_row", "pub_time", "shares", "shares_at_cap", "text_id", "text_mode"]].join(
        jev_lookup, on="text_id"
    )
    df["day"] = df["pub_time"].dt.strftime("%Y-%m-%d")
    df["uncapped_shares"] = np.where(df["shares_at_cap"], 0, df["shares"])

    lit_w = row_sets["coord_witness_literal"]
    jev_w = row_sets["coord_witness_jev095"]
    lit_n = row_sets["coord_node_events_literal"]
    jev_n = row_sets["coord_node_events_jev095"]
    hs_r = row_sets["high_share"]

    rows: list[dict[str, Any]] = []
    for day, grp in df.groupby("day", sort=True):
        total_p = int(len(grp))
        uncapped_p = int((~grp["shares_at_cap"]).sum())
        capped_p = total_p - uncapped_p
        total_sh = int(grp["uncapped_shares"].sum())

        g_lit = grp.loc[grp["excel_row"].isin(lit_w)]
        g_jev = grp.loc[grp["excel_row"].isin(jev_w)]
        g_hs = grp.loc[grp["excel_row"].isin(hs_r)]

        sh_lit = int(g_lit["uncapped_shares"].sum())
        sh_jev = int(g_jev["uncapped_shares"].sum())
        sh_hs = int(g_hs["uncapped_shares"].sum())

        rows.append(
            {
                "day": str(day),
                "total_posts": total_p,
                "shares_uncapped_posts": uncapped_p,
                "capped_share_posts": capped_p,
                "uncapped_shares_sum": total_sh,
                "coord_lit_posts": int(len(g_lit)),
                "coord_lit_post_pct": (100.0 * len(g_lit) / total_p) if total_p else 0.0,
                "coord_lit_uncapped_shares": sh_lit,
                "coord_lit_share_pct": (100.0 * sh_lit / total_sh) if total_sh else 0.0,
                "coord_jev_posts": int(len(g_jev)),
                "coord_jev_post_pct": (100.0 * len(g_jev) / total_p) if total_p else 0.0,
                "coord_jev_uncapped_shares": sh_jev,
                "coord_jev_top3_uncapped_shares": int(g_jev["uncapped_shares"].nlargest(3).sum()),
                "coord_jev_share_pct": (100.0 * sh_jev / total_sh) if total_sh else 0.0,
                "coord_node_lit_posts": int(grp["excel_row"].isin(lit_n).sum()),
                "coord_node_jev_posts": int(grp["excel_row"].isin(jev_n).sum()),
                "high_share_posts": int(len(g_hs)),
                "high_share_post_pct": (100.0 * len(g_hs) / total_p) if total_p else 0.0,
                "high_share_uncapped_shares": sh_hs,
                "high_share_share_pct": (100.0 * sh_hs / total_sh) if total_sh else 0.0,
                **{f"coord_lit_{a}": int(g_lit[f"jev_{a}"].eq("present").sum()) for a in AXES},
                **{f"coord_jev_{a}": int(g_jev[f"jev_{a}"].eq("present").sum()) for a in AXES},
                **{f"high_share_{a}": int(g_hs[f"jev_{a}"].eq("present").sum()) for a in AXES},
            }
        )
    return pd.DataFrame.from_records(rows)


def run(
    foundation_dir: Path = DEFAULT_OUT,
    anomaly_dir: Path = DEFAULT_ANOMALY_DIR,
    coord_dir: Path = DEFAULT_COORD_DIR,
    jev_dir: Path | None = None,
    output_dir: Path = DEFAULT_SYNTHESIS_DIR,
    send: bool = False,
    random_n: int = RANDOM_BASELINE_N,
    jev_client: JevClient | None = None,
) -> dict[str, Any]:
    """执行第 4 步综合分析并写出全部数据表、图 5 与校验 manifest.json。"""
    from .synthesis_figures import render_synthesis_figure

    jev_merged_dir = jev_dir or (coord_dir / "jev_merged")
    hashes = verify_upstream(foundation_dir, anomaly_dir, coord_dir, jev_merged_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    posts = pd.read_parquet(foundation_dir / "01_posts_clean.parquet")
    unique_texts = pd.read_parquet(foundation_dir / "01_unique_texts.parquet")
    post_anom = pd.read_parquet(anomaly_dir / "02_post_anomalies.parquet")
    acc_anom = pd.read_parquet(anomaly_dir / "02_account_anomalies.parquet")

    lit_edges = pd.read_parquet(coord_dir / "03_validated_edges.parquet")
    lit_events = pd.read_parquet(coord_dir / "03_bipartite_events.parquet")
    lit_members = pd.read_parquet(coord_dir / "03_event_members.parquet")

    jev_edges = pd.read_parquet(jev_merged_dir / "03_validated_edges.parquet")
    jev_events = pd.read_parquet(jev_merged_dir / "03_bipartite_events.parquet")
    jev_members = pd.read_parquet(jev_merged_dir / "03_event_members.parquet")
    opposite_df = pd.read_parquet(jev_merged_dir / "03_opposite_or_diff_fact.parquet")

    role_df, quadrant_df = build_role_synthesis(acc_anom, post_anom, lit_edges, jev_edges)
    rev_audit, rev_witness = audit_reversals(posts, opposite_df, lit_edges, jev_edges)

    lit_witness_rows, lit_node_rows = coord_event_row_sets(lit_events, lit_members, lit_edges, 60)
    jev_witness_rows, jev_node_rows = coord_event_row_sets(jev_events, jev_members, jev_edges, 60)
    high_share_rows = {int(r) for r in post_anom.loc[post_anom["high_share"].fillna(False), "excel_row"]}
    random_rows = {
        int(r) for r in posts.sample(n=min(random_n, len(posts)), random_state=SEED)["excel_row"]
    }

    row_sets = {
        "random_baseline": random_rows,
        "coord_witness_literal": lit_witness_rows,
        "coord_witness_jev095": jev_witness_rows,
        "coord_witness_gained": jev_witness_rows - lit_witness_rows,
        "coord_witness_lost": lit_witness_rows - jev_witness_rows,
        "coord_node_events_literal": lit_node_rows,
        "coord_node_events_jev095": jev_node_rows,
        "high_share": high_share_rows,
    }
    union_rows = set().union(*row_sets.values())
    target_text_ids = set(posts.loc[posts["excel_row"].isin(union_rows), "text_id"].astype(str))

    ecology_ledger = classify_ecology_texts(
        unique_texts=unique_texts,
        target_text_ids=target_text_ids,
        out_dir=output_dir,
        allow_network=send,
        client=jev_client,
    )
    ecology_comp = summarize_ecology_sets(posts, unique_texts, ecology_ledger, row_sets)
    daily_df = build_daily_dynamics(posts, ecology_ledger, row_sets)

    role_df.to_parquet(output_dir / "04_role_synthesis.parquet", index=False)
    quadrant_df.to_csv(output_dir / "04_quadrant_summary.csv", index=False)
    rev_audit.to_parquet(output_dir / "04_reversal_audit.parquet", index=False)
    rev_witness.to_parquet(output_dir / "04_reversal_witnesses.parquet", index=False)
    ecology_comp.to_csv(output_dir / "04_ecology_comparison.csv", index=False)
    daily_df.to_csv(output_dir / "04_daily_dynamics.csv", index=False)

    render_synthesis_figure(role_df, ecology_comp, daily_df, output_dir)

    summary = {
        "seed": SEED,
        "jev_model": JEV_MODEL,
        "jev_host": JEV_HOST,
        "ecology_questions_sha256": sha256_json(ECOLOGY_QUESTIONS),
        "random_baseline_n": len(random_rows),
        "accounts_total": int(len(role_df)),
        "accounts_scored": int(role_df["eligible"].sum()),
        "accounts_unscored": int((~role_df["eligible"]).sum()),
        "coord_nodes_retained": int((role_df["lit_sig_partners"].gt(0) & role_df["jev_sig_partners"].gt(0)).sum()),
        "coord_nodes_gained": int(role_df["gained_in_jev095"].sum()),
        "coord_nodes_lost": int(role_df["lost_in_jev095"].sum()),
        "literal_roles": role_df["lit_role"].value_counts().to_dict(),
        "jev095_roles": role_df["jev_role"].value_counts().to_dict(),
        "reversal_pairs_audited": int(len(rev_audit)),
        "reversal_same_account_pairs": int(rev_audit["same_account_count"].gt(0).sum()),
        "reversal_lit60_coord_pairs": int(rev_audit["lit60_sig_pair_count"].gt(0).sum()),
        "reversal_jev60_coord_pairs": int(rev_audit["jev60_sig_pair_count"].gt(0).sum()),
        "reversal_witness_rows": int(len(rev_witness)),
        "target_post_counts": {k: len(v) for k, v in row_sets.items()},
        "target_unique_texts_total": int(len(ecology_ledger)),
        "target_unique_texts_readable": int((~ecology_ledger["text_mode"].eq("empty")).sum()),
        **hashes,
    }
    write_json(output_dir / "manifest.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foundation-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--anomaly-dir", type=Path, default=DEFAULT_ANOMALY_DIR)
    parser.add_argument("--coord-dir", type=Path, default=DEFAULT_COORD_DIR)
    parser.add_argument("--jev-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_SYNTHESIS_DIR)
    parser.add_argument("--send", action="store_true", help="允许联网调用 Jev 补充未缓存的可读样本三轴分类")
    args = parser.parse_args()
    result = run(
        foundation_dir=args.foundation_dir,
        anomaly_dir=args.anomaly_dir,
        coord_dir=args.coord_dir,
        jev_dir=args.jev_dir,
        output_dir=args.output,
        send=args.send,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
