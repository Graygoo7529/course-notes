from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx
import pandas as pd

from ai_coding_control.inference import infer
from ai_coding_control.results import cohort, contrast, period_rates
from ai_coding_control.semantic import PRIMARY, Item, batches, controls, decode, masked, parse, request


class MeasurementTests(unittest.TestCase):
    def test_mask_and_separate_turns(self) -> None:
        text = masked("> I trust it.\n@bob I don't. See https://example.com or bob@example.org")
        self.assertEqual(text, "[contact] I don't. See [link] or [contact]")
        items = [Item(kind, i, i % 5, "first", "second") for kind in ("change", "comment") for i in range(23)]
        jobs = batches(items, 4)
        self.assertCountEqual([x for job in jobs for x in job], items)
        for job in jobs:
            self.assertEqual(len({x.story for x in job}), len(job))
            self.assertEqual(len({x.kind for x in job}), 1)
            self.assertEqual(json.loads(request(job, PRIMARY)["messages"][1]["content"])[0],
                             [0, "first", "second"])

    def test_check_same_software_and_copy_evidence(self) -> None:
        item = controls()[0]
        with self.assertRaisesRegex(ValueError, "Same-system"):
            decode(item, ["in", "na", "na", "na", "na", "na", "WP", "na", "working app"])
        r = decode(Item("evidence", 1, 1, "", item.right), ["", "paraphrased text", "working app"])
        self.assertTrue(r["W"])
        self.assertFalse(r["C"] or r["P"])
        self.assertEqual(decode(controls()[8], ["in", "S", "keep", "prototypes"])["revision"], "keep")

    def test_malformed_order_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "order"):
            parse(controls()[:1], {"choices": [{"message": {"content": '{"rows":[[1,"out"]]}'}}]})

    def test_split_and_replay_without_network(self) -> None:
        calls = []

        def mock(req: httpx.Request) -> httpx.Response:
            calls.append(req)
            # Returning only one label forces a split when the input has two items.
            return httpx.Response(200, json={"model": PRIMARY, "choices": [
                {"message": {"content": '{"rows":[[0,"out"]]}'}}]})

        with tempfile.TemporaryDirectory() as d, httpx.Client(transport=httpx.MockTransport(mock)) as client:
            batch = controls()[:2]
            first = infer(batch, PRIMARY, client, Path(d))
            self.assertEqual(len(calls), 3)
            self.assertEqual(first, infer(batch, PRIMARY, None, Path(d)))
            with self.assertRaises(FileNotFoundError):
                infer(batch, "other-model", None, Path(d))


class AnalysisTests(unittest.TestCase):
    def test_frame_denominators(self) -> None:
        # One large positive thread but only one of two threads in A; topic A is 80% of the frame.
        data = pd.DataFrame({"period": ["p"] * 10, "story_id": [1] * 8 + [2, 3], "C": [1] * 8 + [0, 0]})
        strata = pd.DataFrame({"period": ["p"] * 3, "story_id": [1, 2, 3],
                               "topic": ["A", "A", "B"], "candidates": [8, 8, 2]}).set_index("story_id")
        row = period_rates(data, strata, ["C"], "all")[0]
        self.assertEqual((row["pooled"], row["fixed"], row["mix"]), (.8, .25, .4))
        self.assertEqual((row["low"], row["high"]), (0, .5))
        with self.assertRaisesRegex(ValueError, "Missing entire topic"):
            period_rates(data[data.story_id != 3], strata, ["C"], "all")

    def test_shared_topic_means_same_account_and_topic(self) -> None:
        frame = pd.DataFrame({"account": ["a", "a", "a", "b", "b"], "year": ["x", "y", "y", "x", "y"],
                              "topic": ["A", "A", "B", "B", "C"], "C": [1, 0, 1, 1, 1], "T": 0, "R": 0})
        x = cohort(frame)
        self.assertEqual(list(x[x.group == "shared_topic"].C), [1, 0])
        self.assertEqual(list(x[x.group == "shared"].C), [1, .75])

    def test_contrast_drops_unpaired_and_repeated_partner(self) -> None:
        data = pd.DataFrame({"a1": [1, 1, 2, 2, 3], "story_id": [1, 1, 2, 2, 3],
                             "partner": ["b", "c", "x", "x", "d"],
                             "stance": ["challenge", "support", "challenge", "support", "support"],
                             "added": [True, False, False, True, False]})
        paired = contrast(data, True, "added")
        self.assertEqual((paired["units"], paired["difference"]), (1, 1))
        self.assertEqual(contrast(data, False, "added")["difference"], 0)
        self.assertEqual(contrast(data.iloc[2:], True, "added")["units"], 0)

    def test_bootstrap_resamples_whole_threads_for_both_units(self) -> None:
        data = pd.DataFrame([dict(story_id=i, a1=2*i+k, partner=stance, stance=stance,
                                  added=(stance == "challenge") == bool(k))
                             for i in range(20) for k in (0, 1) for stance in ("challenge", "support")])
        for matched in (False, True):
            result = contrast(data, matched, "added")
            self.assertEqual((result["low"], result["high"]), (0, 0))
