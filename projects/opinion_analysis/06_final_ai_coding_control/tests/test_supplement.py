from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from ai_coding_control.dialogue import JEV, PRIMARY, pairs, predict, summarize, visibility
from ai_coding_control.hn import load_sample
from ai_coding_control.participation import paired_rates, same_genre_null
from ai_coding_control.semantic import Item, decode
from ai_coding_control.supplement import genres


class ParticipationTests(unittest.TestCase):
    def test_frozen_overlap(self) -> None:
        labels = genres()
        self.assertEqual(labels.value_counts().to_dict(), {"product": 28, "other": 25})
        self.assertEqual(len(set(labels.index) - set(load_sample())), 48)

    def test_shuffle_preserves_active_month_and_ignores_repeat_posts(self) -> None:
        # The two quarters line up perfectly. Only users sharing a Q4 month may trade.
        frame = pd.DataFrame({"account": list("abcabc"), "story_id": [1, 2, 1, 3, 4, 5],
                              "month": [7, 7, 7, 10, 10, 11], "product_title": [1, 0, 1, 1, 0, 1]})
        result = same_genre_null(frame)
        self.assertEqual(result["accounts"], 3)
        self.assertEqual(result["movable"], 2)
        self.assertEqual(result["observed"], 1)
        self.assertAlmostEqual(result["expected"], 2 / 3, delta=.02)
        self.assertEqual(same_genre_null(pd.concat([frame, frame.iloc[[0]]])), result)

    def test_shared_user_is_unit_not_comment(self) -> None:
        frame = pd.DataFrame({"account": list("aaabbc"), "product_title": [True, True, False, True, False, True],
                              "C": [1, 0, 1, 0, 0, 1]})
        r = paired_rates(frame, ["C"])[0]
        self.assertEqual((r["accounts"], r["product"], r["other"]), (2, .25, .5))
        self.assertEqual((r["higher_other"], r["higher_product"]), (1, 0))


class DialogueTests(unittest.TestCase):
    def test_joint_outcome_keeps_nonreturns_and_requires_both_raters(self) -> None:
        stance = ["challenge", "challenge", "support"]
        edges = pd.DataFrame({"story_id": 10, "a1": 1, "partner": ["a", "b", "c"], "a2": [7, None, 9],
                              PRIMARY: stance, JEV: stance, "agreement": stance})
        turns = pd.DataFrame({"added": [True, True]}, index=pd.Index([0, 2]))
        second = pd.DataFrame({"task": "change", "key": [0, 2], "added": ["yes", "no"]})
        with patch("ai_coding_control.dialogue.labels", return_value=second):
            rows = visibility(edges, turns).set_index("source")
        self.assertEqual(rows.at["agreement", "challenge"], .5)
        self.assertEqual(rows.at["agreement", "support"], 0)
        self.assertEqual(rows.at[PRIMARY, "support"], 1)

    def test_reserve_quotes_belong_to_their_own_turns(self) -> None:
        pair = Item("reserve", 1, 1, "AI saves time.", "I review the code.")
        self.assertTrue(decode(pair, ["saves time", "I review"])["supported"])
        self.assertFalse(decode(pair, ["I review", "saves time"])["supported"])
        self.assertFalse(decode(pair, [])["supported"])
        with self.assertRaises(ValueError):
            decode(pair, ["", "I review"])

    def test_opening_pairs_include_equal_stances_and_exclude_questions(self) -> None:
        frame = pd.DataFrame({"story_id": [1] * 5, "a1": [1, 1, 1, 1, 2],
                              "returned": [True, False, False, True, False],
                              "test": ["challenge", "challenge", "support", "ask", "challenge"],
                              "length": [4, 1, 2, 8, 9], "lag": 0, "question": 0})
        matched = pairs(frame, "test")
        self.assertEqual(matched.challenge.tolist(), [0, 1])
        self.assertEqual(matched.length.tolist(), [3, 2])

    def test_ranking_holds_out_the_whole_thread(self) -> None:
        # Each story is perfectly predictable in-sample but has the opposite direction in the other.
        frame = pd.DataFrame({"story_id": [1, 1, 2, 2], "a1": [1, 2, 3, 4],
                              "answered": [10, 11, 12, 13], "unanswered": [14, 15, 16, 17],
                              "challenge": [1, 1, -1, -1], "length": 0, "question": 0, "lag": 0})
        scores = predict(frame)
        self.assertTrue(np.all(scores.stance_hit == 0))
        self.assertTrue(np.all(scores.baseline_hit == .5))
        extra = pd.concat([scores, scores.iloc[[0]]], ignore_index=True)
        extra.loc[4, "stance_hit"] = 1
        self.assertEqual(summarize(extra, "test")["stance_hit"], .125)
