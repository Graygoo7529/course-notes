"""纯离线回归：不读取本机密钥，不需要外部服务。"""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from portrait_studio import language as lang
from scripts.evaluate_language import CASES, CHECK, CONTEXTS, evaluate, score


class LanguageTest(unittest.TestCase):
    query = lang.Query("发丝的宽度帮我收窄35%", lang.Context(False, 80, 480), 7)
    fields = {"gate": "可完整执行", "width": "画细", "ink": "无", "count": "无",
              "style": "无", "bg": "无", "eyes": "无"}

    def test_offline_and_locally_resolved_never_send(self) -> None:
        with patch.object(lang, "_post", side_effect=AssertionError("不应联网")):
            with self.assertRaises(ValueError):
                lang.suggest(self.query, online=False)
            local = lang.suggest(replace(self.query, text="画细35%"), online=True)
            self.assertEqual(local["source"], "rules")
            for text in ("加450笔", "头发画20笔", "画一张水彩", "a"*241, "刘海再添3笔",
                         "画细10%，线宽不变", "加粗100%", "再加20笔，笔数不变"):
                with self.assertRaises(ValueError):
                    lang.suggest(replace(self.query, text=text), online=True)

    def test_agreement_and_refusal(self) -> None:
        q = self.query
        with patch.object(lang, "rewrite", return_value=("画细35%", {})), \
                patch.object(lang, "decisions", return_value=([self.fields], {})):
            plan = lang.suggest(q, online=True)["plan"]
            self.assertEqual(plan["operations"][0]["base_revision"], 7)
            self.assertEqual(plan["operations"][0]["value"], 0.65)
        for fields in ({}, dict(self.fields, gate="拒答"), dict(self.fields, width="加粗"),
                       dict(self.fields, bg="背景留白"), dict(self.fields, ink="画淡")):
            with self.assertRaises(ValueError):
                lang.agreed(q, "画细35%", fields)
        self.assertEqual(lang.decision_text(q, dict(self.fields, gate="追问")), "追问")

    def test_restore_or_white_needs_clarification(self) -> None:
        query = replace(self.query, text="把后面的颜色撤掉，发丝用墨量降12%",
                        context=replace(self.query.context, background_changed=True))
        fields = dict(self.fields, width="无", ink="画淡", bg="恢复原背景")
        with self.assertRaisesRegex(ValueError, "恢复原背景.*背景留白"):
            lang.agreed(query, "背景留白，画淡12%", fields)
        with patch.object(lang, "_post", side_effect=AssertionError("不应联网")):
            for text in (query.text, "请清空背景", "把身后的底色擦掉"):
                with self.assertRaisesRegex(ValueError, "恢复原背景.*背景留白"):
                    lang.suggest(replace(query, text=text), online=True)
            for text in ("恢复原背景，画淡12%", "背景留白，画淡12%"):
                self.assertEqual(lang.suggest(replace(query, text=text), online=True)["source"], "rules")

    def test_reject_dropped_limits_and_changed_units(self) -> None:
        for text, proposed in [
            ("只给左边的刘海加5笔", "头发加5笔"),
            ("眉眼不要动，再补20笔", "头发加20笔"),
            ("发丝再补两笔", "头发加20笔"),
            ("发丝再补两笔", "画细2%"),
            ("给发丝多添+3笔", "头发加3笔"),
            ("给发丝多添2.5笔", "头发加25笔"),
            ("只改背景，发丝再添十笔", "头发加10笔"),
            ("笔数不变，再补15笔", "头发加15笔"),
            ("别变粗，线条给我加粗5%", "加粗5%"),
            ("请给这层发丝追加450笔", "头发加450笔"),
            ("线宽调到最初的80%", "画细80%"),
        ]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                lang.checked_proposal(replace(self.query, text=text), proposed)
        with self.assertRaises(ValueError):
            lang.validate(replace(self.query, context=lang.Context(False, 80, 480, False)), "背景留白")

    def test_service_response_not_trusted(self) -> None:
        with patch.object(lang, "_post", return_value=({"answers": []}, {})):
            with self.assertRaises(RuntimeError):
                lang.decisions([self.query])
        with patch.object(lang, "_post", return_value=({"status": "incomplete"}, {})):
            with self.assertRaises(RuntimeError):
                lang.rewrite(self.query)
        with patch.object(lang, "_post", return_value=({"status": "completed", "output": [
                {"type": "message", "content": [{"type": "refusal"}]}]}, {})):
            self.assertEqual(lang.rewrite(self.query)[0], "追问")

    def test_payload_has_no_history_or_version(self) -> None:
        payload = self.query.payload()
        self.assertEqual(set(payload), {"text", "context"})
        self.assertNotIn("base", payload["context"])
        self.assertNotIn("path", payload["context"])
        self.assertNotIn("frame", payload["context"])

    def test_scoring_and_replay(self) -> None:
        result = score(self.query, "画细35%", self.fields, "加粗35%")
        self.assertEqual(result["outcomes"]["llm"], "wrong")
        self.assertEqual(result["outcomes"]["rules+agreement"], "miss")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"answers.json").write_text('{"hashes":{}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "回放"):
                evaluate(root/"out", root/"answers.json")

    def test_development_labels(self) -> None:
        texts = set()
        for path, size in [(CASES, 48), (CHECK, 24)]:
            groups = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(sum(map(len, groups.values())), size)
            for cases in groups.values():
                for mode, text, gold in cases:
                    self.assertNotIn(text, texts)
                    texts.add(text)
                    if gold is not None:
                        lang.validate(lang.Query(text, CONTEXTS[mode], int(mode == "edit")), gold)
