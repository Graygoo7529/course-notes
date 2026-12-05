"""用合成快照核对从原行、文本形态到跨日期换秒的统计单位。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from midterm_cib.clock import all_seconds, compare
from midterm_cib.config import EXPECTED_COLUMNS
from midterm_cib.models import ECOLOGY_QUESTIONS, JevClient
from midterm_cib.prepare import prepare, review_sheet, summarize
from midterm_cib.texts import describe, normalize


def sample() -> pd.DataFrame:
    a = "2024-03-01 12:02:00"
    b = "2024-03-02 13:03:00"
    desc = "缅怀宗庆后先生，纪念品请点购物车下单。"
    records = [
        (1, a, desc, 5, 6, "甲", 10), (2, a, desc, 5, 6, "甲", 10),
        (3, a, desc, 5, 7, "甲", 10), (4, b, desc, 5, 6, "甲", 10),
        (5, a, desc, 0, 100000, "乙", 11), (6, b, "", 100000, 0, "丙", 0),
    ]
    return pd.DataFrame.from_records(records, columns=EXPECTED_COLUMNS)


class FoundationTests(unittest.TestCase):
    def test_split_conserves_direction_and_order(self):
        d = describe(normalize("＃Ａ #乙#Ａ\\n没有\u200b下架１２瓶"))
        self.assertEqual(d["body"], "没有下架12瓶")
        self.assertEqual(d["tag_seq"], ["a", "乙", "a"])
        self.assertFalse(d["ambiguous_tag"])
        self.assertEqual(d["text_mode"], "short_slogan")
        double_hash = describe(normalize("#娃哈哈# #2024·杭州[话题]# 正文测试"))
        self.assertEqual(double_hash["tag_seq"], ["娃哈哈", "2024·杭州"])
        self.assertEqual(double_hash["body"], "正文测试")
        glued = describe(normalize("#农夫山泉今天我去大型超市看了一下整面货架上全都是饮料产品"))
        self.assertTrue(glued["ambiguous_tag"])
        self.assertEqual(glued["tag_seq"], [])
        self.assertEqual(glued["text_mode"], "narrative")
        self.assertEqual(describe(normalize("#品牌[话题]！"))["text_mode"], "tag_only")
        self.assertEqual(describe("💧")["text_mode"], "empty")
        self.assertEqual(describe("宗庆后去世后商品下架")["anchor_mourning"], "")
        self.assertTrue(describe("宗庆后去世后商品下架")["mentions_death"])

    def test_traceable_dedup_and_multilabel(self):
        posts, texts, mapping = prepare(sample())
        self.assertEqual(mapping["excel_row_kept"].tolist(), [2, 2, 4, 5, 6, 7])
        self.assertEqual(posts["possible_snapshot"].sum(), 2)
        self.assertEqual(posts["anchor_pattern"].tolist(), ["mourning+commerce"] * 4 + ["unreadable"])
        self.assertEqual(posts["description_missing"].sum(), 1)
        self.assertEqual(texts["posts"].sum(), 5)
        self.assertNotIn("帐号昵称", posts)
        cov, daily = summarize(posts)
        self.assertEqual(daily["posts"].sum(), 5)
        self.assertEqual(cov.set_index("use").at["interactions_both_uncapped", "posts"], 3)
        review = review_sheet(posts, texts)
        self.assertTrue(review["review_mourning"].eq("").all())
        self.assertNotIn("anchor_pattern", review)

    def test_invalid_time_rejected(self):
        raw = sample()
        raw.loc[0, "发表时间"] = "not a date"
        with self.assertRaises(ValueError):
            prepare(raw)

    def test_recurrence_counts_accounts_not_records(self):
        got = all_seconds(np.array([0, 0, 0, 0, 1, 1]), np.array([0, 0, 1, 1, 0, 1]),
                          np.array([0, 0, 0, 1, 1, 1]), 2)
        self.assertEqual(got[:2].tolist(), [1, 1])
        self.assertEqual(got.sum(), 2)
        posts, _, _ = prepare(sample())
        report, null = compare(posts, draws=9, seed=42)
        self.assertEqual(report["distinct_account_times"], 4)
        self.assertEqual(report["accounts_active_on_multiple_days"], 1)
        self.assertTrue(null.second_00.eq(1).all())  # 两个日期×小时块内全为 :00
        self.assertEqual(report["p_00_one_sided"], 1)

    def test_date_hour_baseline_does_not_transfer_seconds_between_hours(self):
        slots = pd.DataFrame({
            "account_id": ["甲", "乙", "甲", "乙"],
            "pub_time": pd.to_datetime(["2024-03-02 09:01:00", "2024-03-01 12:15:01",
                                        "2024-03-01 09:01:00", "2024-03-02 12:01:01"]),
        })
        _, null = compare(slots, draws=20, seed=42)
        self.assertTrue(null[["second_00", "second_01"]].eq(1).all().all())

    def test_three_questions_single_request_and_cache_replay(self):
        choices = {"controversy": "unclear", "mourning": "present", "commerce": "present"}
        answers = {q: {"type": "choice", "choice": choice, "confidence": 1,
                       "probabilities": {s: float(s == choice) for s in spec["criteria"]}}
                   for (q, spec) in ECOLOGY_QUESTIONS.items() for choice in [choices[q]]}
        with tempfile.TemporaryDirectory() as directory:
            client = JevClient(Path(directory) / "test.sqlite3")
            http = MagicMock()
            http.return_value.__enter__.return_value.read.return_value = json.dumps(
                {"model": client.model, "answers": answers}).encode()
            with patch("midterm_cib.models.urlopen", http), patch("midterm_cib.models.load_credential", return_value="test"):
                result, fresh = client.decide_many(["合成测试。"], ECOLOGY_QUESTIONS)
                replay, cached = client.decide_many(["合成测试。"], ECOLOGY_QUESTIONS, allow_network=False)
            http.assert_called_once()
            self.assertEqual(json.loads(http.call_args.args[0].data)["questions"], ECOLOGY_QUESTIONS)
            self.assertEqual(fresh["network_fetched"], 1)
            self.assertEqual(cached["network_fetched"], 0)
            self.assertEqual({q: a["choice"] for q, a in result[0]["answers"].items()}, choices)
            self.assertEqual(replay, result)
