import unittest

import numpy as np
import pandas as pd

from coordination.behavior import FEATURES
from coordination.submission import individual_evidence, scoped_pairs, scopes


class SubmissionTest(unittest.TestCase):
    def test_family_scope_overrides_rule_and_short_text_can_remain_unknown(self):
        posts = pd.DataFrame({
            "excel_row": [2, 3, 4, 5], "body": ["抵制农夫山泉", "怀念宗庆后", "娃哈哈真好", "普通商品"],
            "relevance": ["related", "related", "related", "unrelated"],
            "template": ["T1", "T2", None, None],
        })
        mapping = pd.DataFrame({"excel_row": [2, 3], "exact_template": ["T1", "T2"],
                                "template": ["F1", "F1"]})
        result = scopes(posts, mapping, pd.Series({"F1": "background"}))
        self.assertEqual(result["scope"].tolist(), ["background", "background", "unclear"])
        with self.assertRaisesRegex(ValueError, "不一致"):
            scopes(posts, mapping.assign(exact_template=["T2", "T1"]), pd.Series({"F1": "direct"}))

    def test_scope_requires_two_distinct_nonambiguous_families(self):
        ev = pd.DataFrame({
            "u": ["a"] * 4, "v": ["b"] * 4, "template": ["F1", "F1", "F2", "F3"],
            "event": ["E1", "E2", "E3", "E4"], "event_date": [1, 2, 1, 2], "weight": [1.] * 4,
        })
        known = {"F1", "F2", "F3"}
        uncertain = {frozenset({"F1", "F2"})}
        for allowed, expected, candidates in [({"F1"}, 0, 0), ({"F1", "F2"}, 0, 1), (known, 1, 1)]:
            core, _, count = scoped_pairs(ev, allowed, known, uncertain)
            self.assertEqual((len(core), count), (expected, candidates))
            if expected:
                self.assertTrue(core["cross_day"].iloc[0])
                self.assertEqual(core["weight"].iloc[0], 4.)

    def test_breadth_is_unique_across_neighbors_and_missing_is_not_zero(self):
        f = pd.DataFrame({col: [1., 1., 2., 3., 4., 5.] for col in FEATURES})
        f["account"] = list("abcdef")
        ev = pd.DataFrame({"u": ["a", "a", "a", "a"], "v": ["b", "b", "z", "z"],
                           "template": ["T1", "T2", "T1", "T2"]})
        result = individual_evidence(f, pd.Series(list("abcdefz")), ev, 42).set_index("account")
        self.assertEqual(result.loc["a", "breadth"], 2)
        self.assertEqual(result.loc["a", "percentile"], result.loc["b", "percentile"])
        self.assertTrue(np.isnan(result.loc["z", "percentile"]))
        self.assertEqual(result.loc["z", "breadth"], 2)
        self.assertEqual(result.loc["d", "breadth"], 0)
