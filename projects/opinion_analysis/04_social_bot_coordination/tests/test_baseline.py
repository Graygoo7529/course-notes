import json
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import tomllib
import unittest

from openpyxl import Workbook
import pandas as pd

from coordination.audit import PROJECT, RECORD_FIELDS
from coordination.baseline import run
from coordination.behavior import features
from coordination.events import build_graph
from coordination.posts import describe

CFG = tomllib.loads((PROJECT / "baseline.toml").read_text("utf-8"))


class BaselineTest(unittest.TestCase):
    def test_relevance_and_normalization(self):
        self.assertEqual(describe("#农夫山泉#娃哈哈")[4], "unknown")
        self.assertEqual(describe("东方树叶整箱装")[4], "unrelated")
        self.assertEqual(describe("有本事你也买一送一#娃哈哈")[4], "unknown")
        self.assertEqual(describe("支持娃哈哈，点购物车下单")[4], "related")
        self.assertNotEqual(describe("不支持娃哈哈")[1], describe("支持娃哈哈")[1])
        self.assertEqual(describe("货架上没有娃哈哈，只看到农夫山泉")[4], "related")
        self.assertEqual(describe("ＡＢ\\n１２\u200b#标签。接正文")[1], "ab 12 。接正文")

    def test_features_include_coincident_posts_in_peak_not_fake_cv(self):
        table = pd.DataFrame({"account": ["U1"] * 3, "time": pd.to_datetime(["2024-03-01"] * 3),
                              "body": ["文", "文", "字"], "comparable": [True] * 3,
                              "body_chars": [1] * 3, "duration": [0, 10, 20]})
        row = features(table).iloc[0]
        self.assertEqual(row["peak_hour_fraction"], 1)
        self.assertEqual(row["median_gap_s"], 0)
        self.assertTrue(pd.isna(row["gap_cv"]))
        self.assertAlmostEqual(row["reuse_fraction"], 1 / 3)

    def test_windows_projection_and_workbook_trace(self):
        # A 与 B 在两种不同正文上重复相遇；B 在第一事件内重复发不增加权重。
        first, second = "支持娃哈哈，这是第一篇足够长的测试正文", "农夫山泉回应，这是第二篇不同的测试正文"
        rows = [(0, "A", first), (1, "B", first), (59, "B", first), (60, "C", first),
                (61, "D", first), (122, "E", first), (125, "A", second), (128, "B", second)]
        with tempfile.TemporaryDirectory() as tmp:
            path, out = Path(tmp) / "sample.xlsx", Path(tmp) / "run"
            wb = Workbook()
            sheet = wb.create_sheet("Sheet1")
            sheet.append(["序号", *RECORD_FIELDS])
            for i, (minute, name, text) in enumerate(rows):
                t = (datetime(2024, 3, 1) + timedelta(minutes=minute)).isoformat(sep=" ")
                sheet.append([i, t, text, 0, 0, name, 30])
                if i == 0:
                    sheet.append([99, t, text, 0, 0, name, 30])
            wb.save(path)
            report = run(path, out, CFG)
            self.assertEqual(report["clusters"]["status"], "insufficient_accounts")
            sixty = report["graphs"][60]
            self.assertEqual(sixty["joint_events"], 2)  # 61 分钟没有接到 60 分钟事件尾部
            self.assertEqual(sixty["repeat_edges"], 1)
            self.assertEqual(report["repeat_pairs_in_all_windows"], 1)
            witnesses = [json.loads(line) for line in
                         (out / "w60/repeat_witnesses.jsonl").read_text("utf-8").splitlines()]
            self.assertEqual({w["row_u"] for w in witnesses}, {2, 9})
            self.assertEqual({w["row_v"] for w in witnesses}, {4, 10})
            self.assertEqual(sum(w["weight"] for w in witnesses), 1.5)
            self.assertEqual(len(pd.read_parquet(out / "w60/event_members.parquet")), 6)

    def test_oversize_event_kept_and_no_false_repeat_on_one_template(self):
        rows = pd.DataFrame({"account": ["a", "b", "c", "a", "b", "a", "b"],
                             "template": ["T1"] * 7, "body": ["模板"] * 7,
                             "excel_row": range(2, 9),
                             "time": pd.to_datetime(["2024-03-01"] * 3 + ["2024-03-02"] * 2
                                                    + ["2024-03-03"] * 2)})
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            stats, pairs = build_graph(rows, 60, {**CFG, "max_projection_accounts": 2}, out)
            self.assertEqual(stats["oversize_events_not_projected"], 1)
            self.assertEqual(stats["event_member_records"], 7)
            self.assertEqual(stats["candidate_edges"], 1)
            self.assertEqual(pairs, set())

    def test_empty_graph_is_a_valid_result(self):
        empty = pd.DataFrame({col: [] for col in ["account", "template", "body", "excel_row", "time"]})
        with tempfile.TemporaryDirectory() as tmp:
            stats, pairs = build_graph(empty, 30, CFG, Path(tmp))
            self.assertFalse(pairs)
            self.assertEqual(stats["repeat_nodes"], 0)
