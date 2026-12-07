"""第 4 步综合分析单元测试：未评分侧栏隔离、反转核查、见证帖分离、三轴闭合与指纹门控。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from midterm_cib.config import sha256_file, sha256_json
from midterm_cib.models import ECOLOGY_QUESTIONS, JEV_MODEL
from midterm_cib.synthesis import (
    ECOLOGY_CONTROLS,
    audit_reversals,
    build_daily_dynamics,
    build_role_synthesis,
    coord_event_row_sets,
    run,
    summarize_ecology_sets,
)
from midterm_cib.texts import AXES, describe


def make_ecology_reply(choices: dict[str, str], main_prob: float = 0.90) -> dict:
    answers = {}
    for axis in AXES:
        chosen = choices[axis]
        rem = (1.0 - main_prob) / 2.0
        answers[axis] = {
            "choice": chosen,
            "confidence": main_prob,
            "probabilities": {
                opt: (main_prob if opt == chosen else rem) for opt in ("present", "absent", "unclear")
            },
        }
    return {"model": JEV_MODEL, "answers": answers}


class SynthesisTests(unittest.TestCase):
    def test_ecology_post_text_and_template_denominators(self) -> None:
        posts = pd.DataFrame({
            "excel_row": range(2, 8),
            "text_mode": ["narrative"] * 5 + ["tag_only"],
            "body": ["甲", "甲", "甲", "乙", "丙", ""],
            "text_id": ["a", "a", "a_with_other_tags", "b", "c", "tag"],
        })
        ids = posts.drop_duplicates("text_id")[["text_id"]]
        lex = ids.assign(**{f"anchor_{axis}": "" for axis in AXES})
        ledger = ids.assign(**{f"jev_{axis}": ["present", "absent", "present", "unclear", "present"]
                               for axis in AXES})
        comp = summarize_ecology_sets(posts, lex, ledger, {"coord_witness_literal": set(posts.excel_row)})
        commerce = comp[comp.axis.eq("commerce")].set_index("text_scope")
        row = commerce.loc["narrative_only"]
        self.assertEqual((row.present, row.n_posts, row.unique_present, row.n_unique_texts), (3, 5, 2, 4))
        self.assertEqual((row.present_pct, row.unique_present_pct), (60., 50.))
        self.assertTrue(pd.isna(row.present_ci95_low_pct))
        # 剔除阳性最多的正文（包括同正文不同标签的阴性帖），不是只剔除其阳性行。
        self.assertEqual(row.top_present_body_id, sha256_json("甲"))
        self.assertEqual((row.present_without_top_body, row.posts_without_top_body), (1, 2))
        self.assertEqual(commerce.at["all_posts", "n_posts"], 6)

    def test_daily_shares_use_publication_day_and_only_share_cap(self) -> None:
        posts = pd.DataFrame({
            "excel_row": [2, 3, 4, 5, 6, 7],
            "pub_time": pd.to_datetime(["2024-03-10"] * 5 + ["2024-03-11"]),
            "likes_at_cap": [True, False, False, False, False, False],
            "shares_at_cap": [False, True, False, False, False, False],
            "shares": [90, 100000, 3, 4, 5, 20],
            "text_id": "a", "text_mode": "narrative",
        })
        ledger = pd.DataFrame({"text_id": ["a"], **{f"jev_{a}": ["present"] for a in AXES}})
        sets = {k: set(posts.excel_row) for k in ("coord_node_events_literal", "coord_node_events_jev095",
                                                  "coord_witness_literal", "coord_witness_jev095", "high_share")}
        daily = build_daily_dynamics(posts, ledger, sets).set_index("day")
        self.assertEqual(daily.at["2024-03-10", "shares_uncapped_posts"], 4)
        self.assertEqual(daily.at["2024-03-10", "uncapped_shares_sum"], 102)
        self.assertEqual(daily.at["2024-03-10", "coord_jev_top3_uncapped_shares"], 99)
        self.assertEqual(daily.at["2024-03-11", "uncapped_shares_sum"], 20)

    def test_unscored_never_mixed_into_lower_if_quadrant(self) -> None:
        accounts = pd.DataFrame(
            {
                "account_id": ["U01", "U02", "U03", "U04", "U05"],
                "n_times": [2, 6, 8, 10, 1],
                "days": [2, 3, 4, 5, 1],
                "n_posts": [2, 6, 8, 10, 1],
                "eligible": [False, True, True, True, False],
                "if_percentile": [np.nan, 25.0, 97.5, 96.0, np.nan],
            }
        )
        post_anom = pd.DataFrame(
            {
                "excel_row": [2, 3, 4],
                "account_id": ["U01", "U03", "U04"],
                "high_share": pd.array([False, True, True], dtype="boolean"),
            }
        )
        lit_edges = pd.DataFrame(
            {
                "u": ["U01", "U02"],
                "v": ["U02", "U03"],
                "co_events": [3, 4],
                "distinct_texts": [2, 3],
                "q_main": [0.001, 0.0005],
                "u_first": [2, 1],
                "v_first": [1, 3],
                "ties": [0, 0],
                "significant": [True, True],
                "window_min": [60, 60],
            }
        )
        jev_edges = pd.concat(
            [
                lit_edges,
                pd.DataFrame(
                    {
                        "u": ["U01"],
                        "v": ["U05"],
                        "co_events": [3],
                        "distinct_texts": [1],
                        "q_main": [0.004],
                        "u_first": [1],
                        "v_first": [1],
                        "ties": [1],
                        "significant": [True],
                        "window_min": [60],
                    }
                ),
            ],
            ignore_index=True,
        )

        role_df, quad_df = build_role_synthesis(accounts, post_anom, lit_edges, jev_edges)
        by_id = role_df.set_index("account_id")
        self.assertEqual(by_id.at["U01", "lit_role"], "unscored_coord")
        self.assertEqual(by_id.at["U02", "lit_role"], "lower_if_coord")
        self.assertEqual(by_id.at["U03", "lit_role"], "high_if_coord")
        self.assertEqual(by_id.at["U04", "lit_role"], "high_if_uncoord")
        self.assertEqual(by_id.at["U05", "lit_role"], "baseline_other")
        self.assertEqual(by_id.at["U05", "jev_role"], "unscored_coord")
        self.assertTrue(bool(by_id.at["U05", "gained_in_jev095"]))

        lit_q = quad_df.loc[quad_df["scope"].eq("literal_60m")].set_index("if_band")
        self.assertEqual(int(lit_q.at["unscored", "coord_accounts"]), 1)
        self.assertEqual(int(lit_q.at["ALL_SCORED", "coord_accounts"]), 2)
        self.assertEqual(int(lit_q.at["ALL_ACCOUNTS", "total_accounts"]), 5)

        bad = accounts.copy()
        bad.loc[0, "if_percentile"] = 0.0
        with self.assertRaisesRegex(ValueError, "未评分"):
            build_role_synthesis(bad, post_anom, lit_edges, jev_edges)

    def test_witness_rows_exclude_stranger_in_same_event(self) -> None:
        events = pd.DataFrame({"event_id": [1, 2], "n_accounts": [3, 2], "window_min": [60, 60]})
        members = pd.DataFrame(
            {
                "event_id": [1, 1, 1, 2, 2],
                "account_id": ["U01", "U02", "U99", "U01", "U88"],
                "excel_row": [10, 11, 12, 20, 21],
                "window_min": [60, 60, 60, 60, 60],
            }
        )
        edges = pd.DataFrame(
            {"u": ["U01"], "v": ["U02"], "significant": [True], "window_min": [60]}
        )
        witness_rows, node_rows = coord_event_row_sets(events, members, edges, 60)
        self.assertEqual(witness_rows, {10, 11})
        self.assertEqual(node_rows, {10, 11, 20})

    def test_reversal_audit_and_end_to_end_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f_dir = root / "foundation"
            a_dir = root / "anomaly"
            c_dir = root / "coordination"
            j_dir = c_dir / "jev_merged"
            s_dir = root / "synthesis"
            for d in (f_dir, a_dir, c_dir, j_dir):
                d.mkdir(parents=True, exist_ok=True)

            raw_texts = [
                "超市整排货架摆满甲品牌饮品，没有乙品牌 https://example.com/a",
                "超市整排货架摆满乙品牌饮品，没有甲品牌 @user_demo",
                "缅怀宗庆后先生当年的创业历程与故事分享",
                "",
            ]
            desc = [describe(t) for t in raw_texts]
            unique_texts = pd.DataFrame.from_records(desc)
            unique_texts["anchor_pattern"] = ["no_anchor", "no_anchor", "mourning", "unreadable"]
            unique_texts["posts"] = [1, 1, 1, 1]
            unique_texts["accounts"] = [1, 1, 1, 1]

            posts = pd.DataFrame(
                {
                    "excel_row": [2, 3, 4, 5],
                    "account_id": ["U01", "U02", "U01", "U03"],
                    "pub_time": pd.to_datetime(
                        [
                            "2024-03-07 10:00:00",
                            "2024-03-07 10:15:00",
                            "2024-02-25 12:00:00",
                            "2024-03-08 09:00:00",
                        ]
                    ),
                    "sec_of_min": [0, 0, 0, 0],
                    "likes": [10, 10, 50, 100],
                    "shares": [2, 3, 30, 50],
                    "duration_s": [45, 45, 30, 15],
                    "likes_at_cap": [False, False, False, False],
                    "shares_at_cap": [False, False, False, False],
                    "same_second_multi": [False, False, False, False],
                    "possible_snapshot": [False, False, False, False],
                    "description_missing": [False, False, False, True],
                    "text_id": unique_texts["text_id"].tolist(),
                    "text_mode": unique_texts["text_mode"].tolist(),
                    "body": unique_texts["body"].tolist(),
                    "tag_seq": unique_texts["tag_seq"].tolist(),
                    "ambiguous_tag": unique_texts["ambiguous_tag"].tolist(),
                    "anchor_pattern": unique_texts["anchor_pattern"].tolist(),
                }
            )
            posts.to_parquet(f_dir / "01_posts_clean.parquet", index=False)
            unique_texts.to_parquet(f_dir / "01_unique_texts.parquet", index=False)

            post_anom = pd.DataFrame(
                {
                    "excel_row": [2, 3, 4, 5],
                    "account_id": ["U01", "U02", "U01", "U03"],
                    "high_share": pd.array([False, False, True, True], dtype="boolean"),
                }
            )
            acc_anom = pd.DataFrame(
                {
                    "account_id": ["U01", "U02", "U03"],
                    "n_times": [6, 2, 1],
                    "days": [2, 1, 1],
                    "n_posts": [2, 1, 1],
                    "eligible": [True, False, False],
                    "if_percentile": [96.0, np.nan, np.nan],
                }
            )
            post_anom.to_parquet(a_dir / "02_post_anomalies.parquet", index=False)
            acc_anom.to_parquet(a_dir / "02_account_anomalies.parquet", index=False)

            edges = pd.DataFrame(
                {
                    "u": ["U01"],
                    "v": ["U02"],
                    "co_events": [3],
                    "distinct_texts": [2],
                    "q_main": [0.001],
                    "u_first": [2],
                    "v_first": [1],
                    "ties": [0],
                    "significant": [True],
                    "window_min": [60],
                }
            )
            events = pd.DataFrame({"event_id": [1], "n_accounts": [2], "window_min": [60]})
            members = pd.DataFrame(
                {
                    "event_id": [1, 1],
                    "account_id": ["U01", "U02"],
                    "excel_row": [2, 3],
                    "window_min": [60, 60],
                }
            )
            for d in (c_dir, j_dir):
                edges.to_parquet(d / "03_validated_edges.parquet", index=False)
                events.to_parquet(d / "03_bipartite_events.parquet", index=False)
                members.to_parquet(d / "03_event_members.parquet", index=False)

            bid_a = sha256_json(str(unique_texts["body"].iloc[0]))
            bid_b = sha256_json(str(unique_texts["body"].iloc[1]))
            opp = pd.DataFrame(
                {
                    "pair_id": ["p1"],
                    "a": [bid_a],
                    "b": [bid_b],
                    "cosine": [0.98],
                    "prob_opposite_or_diff_fact": [0.95],
                    "reversal_label": pd.Series(["brand_or_stance_reversal"], dtype="string"),
                    "prob_brand_or_stance_reversal": [0.99],
                }
            )
            opp.to_parquet(j_dir / "03_opposite_or_diff_fact.parquet", index=False)

            wb_sha = "deadbeef"
            posts_sha = sha256_file(f_dir / "01_posts_clean.parquet")
            acc_sha = sha256_file(a_dir / "02_account_anomalies.parquet")
            lit_sha = sha256_file(c_dir / "03_validated_edges.parquet")
            (f_dir / "manifest.json").write_text(json.dumps({"workbook_sha256": wb_sha}), encoding="utf-8")
            (a_dir / "manifest.json").write_text(
                json.dumps({"workbook_sha256": wb_sha, "posts_parquet_sha256": posts_sha}),
                encoding="utf-8",
            )
            (c_dir / "manifest.json").write_text(
                json.dumps({"source_sha256": posts_sha, "anomaly_sha256": acc_sha}),
                encoding="utf-8",
            )
            (j_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "source_sha256": posts_sha,
                        "anomaly_sha256": acc_sha,
                        "baseline_edges_sha256": lit_sha,
                    }
                ),
                encoding="utf-8",
            )

            audit_df, wit_df = audit_reversals(posts, opp, edges, edges)
            self.assertEqual(int(audit_df.at[0, "lit60_sig_pair_count"]), 1)
            self.assertEqual(len(wit_df), 1)
            self.assertNotIn("https://", str(wit_df.at[0, "masked_body_a"]))
            self.assertNotIn("@user_demo", str(wit_df.at[0, "masked_body_b"]))
            self.assertTrue(bool(wit_df.at[0, "same_duration_nonzero"]))

            ctrl_map = {t: exp for t, exp in ECOLOGY_CONTROLS}
            seen_states: list[str] = []

            def fake_decide(states: list[str], schema: dict, **kwargs):
                self.assertEqual(schema, ECOLOGY_QUESTIONS)
                seen_states.extend(states)
                out = []
                for s in states:
                    self.assertNotEqual(s, "")
                    if s in ctrl_map:
                        out.append(make_ecology_reply(ctrl_map[s]))
                    elif "宗庆后" in s:
                        out.append(make_ecology_reply({"controversy": "absent", "mourning": "present", "commerce": "absent"}))
                    else:
                        out.append(make_ecology_reply({"controversy": "present", "mourning": "absent", "commerce": "absent"}))
                return out, {}

            fake_client = MagicMock()
            fake_client.model = JEV_MODEL
            fake_client.decide_many.side_effect = fake_decide

            summary = run(
                foundation_dir=f_dir,
                anomaly_dir=a_dir,
                coord_dir=c_dir,
                jev_dir=j_dir,
                output_dir=s_dir,
                send=False,
                random_n=4,
                jev_client=fake_client,
            )
            self.assertEqual(summary["target_unique_texts_total"], 4)
            self.assertEqual(summary["target_unique_texts_readable"], 3)
            self.assertTrue((s_dir / "synthesis_overview.svg").is_file())

            comp = pd.read_csv(s_dir / "04_ecology_comparison.csv")
            totals = comp["present"] + comp["absent"] + comp["unclear"] + comp["unreadable"]
            self.assertEqual(totals.tolist(), comp["n_posts"].tolist())

            # 篡改上游指纹应被拦截
            (c_dir / "manifest.json").write_text(
                json.dumps({"source_sha256": "tampered", "anomaly_sha256": acc_sha}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "指纹不一致"):
                run(
                    foundation_dir=f_dir,
                    anomaly_dir=a_dir,
                    coord_dir=c_dir,
                    jev_dir=j_dir,
                    output_dir=s_dir,
                    send=False,
                    jev_client=fake_client,
                )


if __name__ == "__main__":
    unittest.main()
