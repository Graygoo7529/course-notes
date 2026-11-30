import tempfile
import unittest
from pathlib import Path

from openpyxl import Workbook

from coordination.audit import audit_workbook


class InputAuditTest(unittest.TestCase):
    def test_counts_raw_and_deduplicated_views_separately(self):
        t = "2024-03-01 12:00:00"
        rows = [
            [1, t, "同一段正文", 0, 1, "甲", 30],
            [2, t, "同一段正文", 0, 1, "甲", 30],  # 仅序号不同，删除
            [3, t, "新正文", 0, 1, "甲", 30],      # 同账号同时间不同正文，保留
            [4, t, "同一段正文", 0, 1, "NA", 30],  # 跨账号复用，保留
            [5, "未知", "", 0, 0, "", 30],
        ]
        columns = ["序号", "发表时间", "简介", "分享量", "点赞量", "帐号昵称", "视频时长(秒)"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.xlsx"
            workbook = Workbook()
            sheet = workbook.create_sheet("Sheet1")
            sheet.append(columns)
            for row in rows:
                sheet.append(row)
            workbook.save(path)
            report = audit_workbook(path)
        self.assertEqual(report["raw"], {
            "rows": 5, "nicknames": 2, "single_post_nicknames": 1, "missing_descriptions": 1,
        })
        clean = report["deduplicated_before_relevance_filter"]
        self.assertEqual(clean["rows"], 4)
        self.assertEqual(clean["duplicates_removed"], 1)
        self.assertEqual(clean["missing_nickname_rows"], 1)
        self.assertEqual(clean["invalid_or_missing_times"], 1)
        self.assertEqual(clean["first_time"], t)

    def test_rejects_wrong_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong.xlsx"
            workbook = Workbook()
            workbook.create_sheet("Sheet1").append(["昵称"])
            workbook.save(path)
            with self.assertRaisesRegex(ValueError, "表头"):
                audit_workbook(path)
