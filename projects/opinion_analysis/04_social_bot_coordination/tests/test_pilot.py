import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from openpyxl import load_workbook
import pandas as pd

from coordination.audit import workbook_hash
from coordination.jev_trial import MODEL, approved_items, ask, credential, read_permission
from coordination.nli import choose
from coordination.pilot import HEADERS, LABELS, blind_sheet, evaluate, gold_labels, sample_cases


class PilotTest(unittest.TestCase):
    def test_sampler_balances_strata_and_blocks_variants(self):
        posts = pd.DataFrame({
            "excel_row": range(2, 8),
            "body": ["农夫山泉存在严重争议需要认真讨论", "农夫山泉存在严重争议！需要认真讨论",
                     "明确支持娃哈哈", "促销券打折商品", "宗庆后轶事", "此事没有根据"],
            "body_chars": [16, 16, 7, 7, 5, 6],
            "relevance": ["related", "related", "related", "unrelated", "unknown", "unknown"],
        })
        a = sample_cases(posts, {2}, 1)
        self.assertEqual(set(a["excel_row"]), {4, 5, 6, 7})
        self.assertEqual(a["stratum"].nunique(), 4)
        pd.testing.assert_frame_equal(a, sample_cases(posts, {2}, 1))
        with self.assertRaises(ValueError):
            sample_cases(posts, {2}, 2)

    def test_nli_abstains_on_low_score_or_close_hypotheses(self):
        for scores in ([0.3, 0.1, 0.1], [0.8, 0.72, 0.01]):
            self.assertEqual(choose(np.array(scores)), "信息不足")
        self.assertEqual(choose(np.array([0.1, 0.8, 0.1])), "事件背景")

    def test_blind_sheet_and_scoring(self):
        cases = pd.DataFrame({"id": ["B001", "B002"], "excel_row": [4, 8], "body": ["=测试", "何事"],
                              "rule": ["related", "unknown"], "stratum": ["related", "unknown_other"]})
        with TemporaryDirectory() as temp:
            run = Path(temp)
            sealed = run / "sealed"
            sealed.mkdir()
            sample = sealed / "cases.parquet"
            cases.to_parquet(sample, index=False)
            digest = workbook_hash(sample)
            (run / "manifest.json").write_text(json.dumps({"cases_sha256": digest}))
            path = run / "blind.xlsx"
            blind_sheet(cases, path)
            with self.assertRaisesRegex(ValueError, "尚无有效人工"):
                gold_labels(path, cases)
            book = load_workbook(path)
            sheet = book["盲标"]
            self.assertEqual(tuple(c.value for c in sheet[1]), HEADERS)
            self.assertEqual(sheet["B2"].data_type, "s")
            sheet["C2"], sheet["D2"] = "事件背景", "测试"
            sheet["C3"], sheet["D3"] = "信息不足", "指代缺失"
            book.save(path)
            book.close()
            pred = sealed / "nli.parquet"
            pd.DataFrame({"id": ["B002", "B001"], "nli": ["信息不足", "直接讨论"]}).to_parquet(pred)
            (sealed / "nli_manifest.json").write_text(json.dumps(
                {"cases_sha256": digest, "predictions_sha256": workbook_hash(pred)}))
            evaluate(run, path)
            result = pd.read_csv(run / "evaluation/comparison.csv")
            self.assertEqual(result["gold"].tolist(), ["事件背景", "信息不足"])
            self.assertEqual(result["nli"].tolist(), ["直接讨论", "信息不足"])
            # 离线模拟已许可子集，只在同题的一行上输出三方结果。
            permission = run / "jev-permission.json"
            permission.write_text(json.dumps([{"id": "B001", "text": "=测试", "approved": True}]))
            approved = workbook_hash(permission)
            jev = sealed / f"jev-{approved}"
            jev.mkdir()
            (jev / "B001.json").write_text(json.dumps({"model": MODEL, "choice": "事件背景"}))
            evaluate(run, path, approved)
            comparison = pd.read_csv(run / f"evaluation-jev-{approved}/comparison.csv")
            self.assertEqual(list(comparison["id"]), ["B001"])
            self.assertEqual(list(comparison["jev"]), ["事件背景"])

    def test_permission_is_exact_and_never_defaults_to_send(self):
        allowed = {"B001": "合成正文"}
        for entry in ({"id": "B001", "text": "合成正文", "approved": False},
                      {"id": "B001", "text": "合成正文", "approved": "true"},
                      {"id": "B001", "text": "换过的输入", "approved": True}):
            with self.assertRaises(ValueError):
                approved_items([entry], allowed)
        with TemporaryDirectory() as temp:
            p = Path(temp) / "permission.json"
            raw = json.dumps([{"id": "B001", "text": "合成正文", "approved": True}]).encode()
            p.write_bytes(raw)
            self.assertEqual(read_permission(p, hashlib.sha256(raw).hexdigest(), allowed), allowed)
            with self.assertRaises(ValueError):
                read_permission(p, "not-the-file-hash", allowed)

    @patch("coordination.jev_trial.HTTPSConnection")
    def test_jev_wire_shape_without_network(self, connection):
        conn = connection.return_value
        resp = conn.getresponse.return_value
        resp.status = 200
        resp.read.return_value = json.dumps({"model": MODEL, "answers": {"scope": {
            "type": "choice", "choice": "无关", "confidence": 0.6, "probabilities": dict.fromkeys(LABELS, 0.25)
        }}, "usage": {"input_tokens": 1}}).encode()
        self.assertEqual(ask("合成正文", "test-only")["choice"], "无关")
        payload = json.loads(conn.request.call_args.kwargs["body"])
        self.assertEqual(payload["state"], "合成正文")
        self.assertEqual(set(payload), {"state", "model", "questions"})
        self.assertEqual(set(payload["questions"]["scope"]["criteria"]), set(LABELS))
        conn.close.assert_called_once()

    def test_credentials_read_local_file_only(self):
        with TemporaryDirectory() as temp, patch.dict("os.environ", {"TYPESAFE_API_KEY": "not-used"}):
            path = Path(temp) / ".env"
            with self.assertRaisesRegex(ValueError, "不存在"):
                credential(path)
            path.write_text('# local config\nTYPESAFE_API_KEY="test-only"\n', encoding="utf-8-sig")
            self.assertEqual(credential(path), "test-only")
            for content in ("TYPESAFE_API_KEY=\n", "TYPESAFE_API_KEY=a\nTYPESAFE_API_KEY=b\n"):
                path.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    credential(path)
