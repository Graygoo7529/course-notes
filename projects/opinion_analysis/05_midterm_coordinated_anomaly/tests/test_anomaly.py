"""分母、样本不足、并列、截断和分层对照决定了第二步的解释边界。"""

import unittest

import numpy as np
import pandas as pd

from midterm_cib.anomaly import MATCH_METRICS, match_clock, prioritize
from midterm_cib.anomaly_metrics import account_metrics, modal_step, post_metrics, rhythm


def posts_frame(likes: list[int], shares: list[int]) -> pd.DataFrame:
    frame = pd.DataFrame({"excel_row": range(2, 2 + len(likes)), "account_id": "A",
                          "likes": likes, "shares": shares})
    return frame.assign(likes_at_cap=frame.likes.eq(100000), shares_at_cap=frame.shares.eq(100000))


class AnomalyTests(unittest.TestCase):
    def test_upper_tail_includes_ties_and_excludes_either_cap(self):
        f = posts_frame([10] * 99 + [11, 10, 100000], [0] * 98 + [35, 35, 100000, 1])
        r = post_metrics(f)
        self.assertEqual(r.bin_n.iloc[0], 100)
        self.assertEqual(r.share_tail.iloc[0], 1)
        self.assertEqual(r.share_tail.iloc[98], .02)
        self.assertEqual(r.exact_tail.iloc[99], 1)
        self.assertEqual(r.high_share.sum(), 0)
        self.assertEqual(r.over_bin_upper.sum(), 2)
        self.assertTrue(r.iloc[-2:].high_share.isna().all())
        f.loc[98, "shares"] = 30
        r = post_metrics(f)
        self.assertTrue(r.high_share.iloc[99])
        self.assertFalse(r.over_bin_upper.iloc[98])  # 额外保守：等于下一档起点不计

    def test_step_on_longest_session_with_integer_tolerance(self):
        r = rhythm(np.array([0, 298, 600, 900, 86400, 86401]))
        self.assertEqual((r["step_s"], r["step_hits"], r["step_run"]), (300, 3, 3))
        self.assertEqual((r["session_gaps"], r["hour_n"]), (3, 4))
        self.assertEqual(modal_step(np.array([98, 102, 1000])), (100, 2))
        r = rhythm(np.arange(0, 3600 * 5, 3600))
        self.assertEqual((r["hour_n"], r["session_gaps"]), (1, 4))
        self.assertTrue(np.isnan(rhythm(np.array([0, 3601, 86400]))["step_fraction"]))

    def test_record_clock_and_content_units_remain_distinct(self):
        f = posts_frame([10] * 8, [1] * 8)
        offsets = [0, 0, 86400, 86400 + 300, 86400 + 600, 86400 + 900, 2, 3]
        f["pub_time"] = pd.to_datetime(offsets, unit="s")
        f["account_id"] = ["A"] * 6 + ["B"] * 2
        f["body"] = ["abcd"] * 6 + [""] * 2
        f["text_mode"] = ["short_slogan"] * 6 + ["empty"] * 2
        f["duration_s"] = [45] * 6 + [10, 0]
        a = account_metrics(f, post_metrics(f))
        x = a.loc["A"]
        self.assertEqual((x.n_posts, x.n_times, x.body_n, x.duration_n), (6, 5, 5, 5))
        self.assertEqual(x.clock_group, "00_only")
        self.assertEqual(x.body_reuse, .8)
        self.assertAlmostEqual(x.duration_weighted, -np.log2(5 / 6))
        rank = prioritize(a)
        self.assertTrue(np.isnan(rank.at["B", "if_percentile"]))
        self.assertTrue(np.isnan(rank.at["B", "body_reuse"]))
        self.assertIn("step_fraction", rank.at["A", "if_features"])

    def test_matching_uses_exposed_weights_and_exact_days(self):
        f = pd.DataFrame({"n_times": [5]*7, "eligible": True, "days": [2, 2, 2, 3, 3, 3, 4],
                          "clock_group": ["both", "01_only", "neither", "00_only", "neither", "neither", "both"]})
        for col in MATCH_METRICS:
            f[col] = [.5, .5, 1., .5, 0., 0., .5]
        _, summary = match_clock(f)
        r = summary.loc[(summary.group == "any") & (summary.feature == "hour_fraction")].iloc[0]
        self.assertEqual((r.cases_observed, r.cases_matched, r.controls_available), (4, 3, 3))
        self.assertAlmostEqual(r.control_mean, 2 / 3)
        self.assertEqual(r.case_mean, .5)
