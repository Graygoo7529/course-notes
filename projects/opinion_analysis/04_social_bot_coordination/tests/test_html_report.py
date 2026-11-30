from dataclasses import replace
from datetime import datetime
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from coordination.html_report import (
    Witness, archive, chapter_html, event_groups, event_matrix, load_witnesses, original_text_digest,
)
from coordination.submission_figures import CHAPTER_FIGURES


class HtmlReportTest(unittest.TestCase):
    def test_only_verified_source_rows_and_separate_raw_text(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            times = pd.to_datetime(["2024-03-12 18:10:52", "2024-03-12 18:12:23", "2024-03-14 10:10:00"])
            data = pd.DataFrame({"excel_row": [11, 12, 13], "account": ["U11111", "U22222", "U33333"],
                                 "time": times, "简介": ["#标签 || 正文", "</script><b>原帖</b>", "不在索引里的私有文案"],
                                 "body": ["正文", "原帖", "不可展示"], "帐号昵称": ["私有昵称"] * 3})
            data.to_parquet(path / "p.parquet", index=False)
            evidence = pd.DataFrame({"复核线索": ["跨账号协同分发"] * 2, "账号代号": ["U11111", "U22222"],
                                     "文案或批次": ["T00159"] * 2, "发表时间": times[:2], "Sheet1原行": [11, 12]})
            evidence.to_csv(path / "e.csv", index=False)
            schedule = pd.DataFrame({"excel_row": [11, 12], "event": ["W1", "W1"]})
            records = load_witnesses(path / "e.csv", path / "p.parquet", schedule)
            page = archive(records)
            self.assertIn("#标签 || 正文", page)
            self.assertIn("&lt;/script&gt;&lt;b&gt;原帖&lt;/b&gt;", page)
            self.assertNotIn("</script>", page)
            self.assertNotIn("私有", page)
            matrix = event_matrix(event_groups(records))
            self.assertIn("href='#post-12'", matrix)
            self.assertIn("91 秒", matrix)
            evidence.loc[0, "账号代号"] = "U99999"
            evidence.to_csv(path / "e.csv", index=False)
            with self.assertRaisesRegex(ValueError, "时间与证据不符"):
                load_witnesses(path / "e.csv", path / "p.parquet", schedule)

    def test_text_fingerprint_binds_original_not_only_normalized_body(self):
        r = Witness(2, "U11111", datetime(2024, 3, 9), "T00159", "W1", "跨账号协同分发", "正文 #一", "正文")
        self.assertNotEqual(original_text_digest([r]), original_text_digest([replace(r, original="正文 #二")]))

    def test_method_figures_are_embedded_in_reading_order(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)
            (dest / "figures").mkdir()
            figures = CHAPTER_FIGURES["method"]
            for f in figures:
                (dest / "figures" / f).write_text("<svg></svg>", "utf-8")
            text = "\n\n中间的读图说明\n\n".join(f"![图 {i}](figures/{f})" for i, f in enumerate(figures))
            html = chapter_html("method", text, [], dest)
            self.assertEqual(html.count("data:image/svg+xml;base64,"), 2)
            self.assertLess(html.index("图 0"), html.index("中间的读图说明"))
            self.assertLess(html.index("中间的读图说明"), html.index("图 1"))
            with self.assertRaisesRegex(ValueError, "图位"):
                chapter_html("method", text.replace(figures[0], "未知.svg"), [], dest)
