import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from coordination.events import build_graph
from coordination.review import compare_pairs, repeat_evidence, unknown_sample, validate_decisions


class ReviewTest(unittest.TestCase):
    def test_rebuild_from_rows_not_old_edges(self):
        # A/B 在两个变体上精确相遇，归并后不再跨模板；同时出现新的 B/C 关系。
        rows = pd.DataFrame({
            "excel_row": range(2, 9), "account": ["a", "b", "a", "b", "c", "b", "c"],
            "template": ["T1", "T1", "T2", "T2", "T1", "T3", "T3"],
            "body": ["甲", "甲", "甲!", "甲!", "甲", "乙", "乙"],
            "time": pd.Timestamp("2024-03-01") + pd.to_timedelta([0, 59, 61, 62, 64, 1500, 1501], unit="min"),
        })
        cfg = {"min_shared_templates": 2, "max_projection_accounts": 200, "seed": 42}
        with tempfile.TemporaryDirectory() as tmp:
            base, merged = Path(tmp) / "base", Path(tmp) / "merged"
            _, old = build_graph(rows, 60, cfg, base)
            rows["exact_template"] = rows["template"]
            rows["template"] = rows["template"].replace({"T2": "T1"})
            _, new = build_graph(rows, 60, cfg, merged)
            self.assertEqual(old, {("a", "b")})
            self.assertEqual(new, {("b", "c")})
            before = pd.read_parquet(base / "edges.parquet")
            after = pd.read_parquet(merged / "edges.parquet")
            ev = repeat_evidence(merged, after)
            ev["event_date"] = ev["time_u"].dt.date  # 本例每个事件在同一天内
            changes = compare_pairs(before, after, ev, {"T1", "T3"}, set()).set_index(["u", "v"])
            self.assertEqual(changes.loc[("a", "b"), "families_after"], 1)
            self.assertEqual(changes.loc[("b", "c"), "exact_before"], 1)
            self.assertTrue(changes.loc[("b", "c"), "distinct_across_dates"])
            witnesses = [json.loads(s) for s in (merged / "repeat_witnesses.jsonl").read_text("utf-8").splitlines()]
            variant = next(r for r in witnesses if r["template"] == "T1")
            self.assertEqual((variant["body_u"], variant["body_v"]), ("甲!", "甲"))
            self.assertEqual((variant["row_u"], variant["row_v"]), (5, 6))
            for families, unsure, status in [
                ({"T1"}, set(), "outside_review"),
                ({"T1", "T3"}, {frozenset(("T1", "T3"))}, "unresolved"),
            ]:
                check = compare_pairs(before, after, ev, families, unsure).set_index(["u", "v"])
                self.assertEqual(check.loc[("b", "c"), "support"], status)
                self.assertFalse(check.loc[("b", "c"), "distinct_across_dates"])

    def test_review_rejects_stale_anchors_missing_scope_and_chains(self):
        rows = pd.DataFrame({"excel_row": [2, 3, 4], "template": ["A", "B", "C"]})
        d = pd.DataFrame({"exact_template": ["A", "B", "C"], "family": ["A", "A", "C"],
                          "anchor_row": [2, 3, 4], "uncertain_with": ["C", "", ""]})
        scope = {"A", "B", "C"}
        self.assertEqual(validate_decisions(d, rows, scope)[1], {frozenset(("A", "C"))})
        for bad in (d.iloc[:2], d.assign(anchor_row=[3, 2, 4]), d.assign(family=["A", "A", "B"])):
            with self.assertRaises(ValueError):
                validate_decisions(bad, rows, scope)

    def test_unknown_sample_uses_unique_bodies_and_first_observed_date(self):
        p = pd.DataFrame({"time": pd.to_datetime(["2024-03-09"] + ["2024-03-01"] * 5),
                          "excel_row": range(2, 8), "reason": ["insufficient_body_evidence"] * 6,
                          "body": ["短", "短", "甲", "乙", "丙", "丁"], "body_chars": [1] * 6})
        sample, counts = unknown_sample(p, 42)
        self.assertEqual(int(counts.sum()), 5)
        self.assertEqual(len(sample), 3)
        self.assertTrue(sample["week"].eq(1).all())
