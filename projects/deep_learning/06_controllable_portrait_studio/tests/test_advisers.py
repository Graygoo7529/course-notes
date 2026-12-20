"""顾问只提供建议；在线响应及额度检查均用替身，不接触真实服务。"""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from portrait_studio.adviser import MODELS, ask, checked, validate_batch, validate_usage
from portrait_studio.application import Workshop
from portrait_studio.assets import synthetic
from portrait_studio.drawing import backdrop
from portrait_studio.feedback import emphasis
from portrait_studio.studio import Studio
from scripts.check_advisers import questions, read
from scripts.evaluate_advisers import cases, score, validate_record, protocol


class AdviserTest(unittest.TestCase):
    row = {"id": 0, "command": "层次水彩，藤紫配杏黄，淡彩，突出人物", "reason": "暮色柔和", "pair": ""}
    usage = {"model": MODELS["openai"], "input_tokens": 20, "output_tokens": 12, "total_tokens": 32}

    def test_local_first_and_opt_in(self):
        with patch("portrait_studio.adviser.ask", side_effect=AssertionError("不应联网")):
            for text in ("暮色水彩", "水彩，浓彩，淡彩", "画成漫画，眼睛不要动", "给头发加十笔"):
                Workshop.propose(text, cloud="openai")
            result = Workshop.propose("背景安静一点，人物不动", cloud="gemini")
            self.assertEqual(result["status"], "clarify")
            self.assertEqual(Workshop.propose("像日落时的海岸，层次水彩，网点底", cloud="openai")["status"], "clarify")
            self.assertEqual(Workshop.propose("像日落时的海岸")["status"], "clarify")
            self.assertEqual(Workshop.propose("多留白", previous="暮色水彩", cloud="gemini")["source"], "rules")
            with self.assertRaises(ValueError):
                Workshop.propose("海上的日落", models=Path("models"), cloud="openai")

    def test_online_result_requires_full_compilation(self):
        text = "日落时的海岸，层次水彩，不要太鲜艳"
        with patch("portrait_studio.adviser.ask", return_value=([self.row], self.usage)) as service:
            result = Workshop.propose(text, cloud="openai")
            service.assert_called_once_with("openai", [{"text": text}])
            self.assertEqual(result["explicit"]["chroma"]["quote"], "不要太鲜艳")
            self.assertEqual(result["suggested"]["palette"], "藤紫配杏黄")
            self.assertNotIn("style", result["suggested"])
            self.assertEqual(result["source"], "openai")
        for command in ("层次水彩，头发画80笔", "层次水彩，浓彩", "层次水彩，淡彩，笔数不变",
                        "层次水彩", "透明水彩，淡彩", "确认", "追问"):
            result = checked(text, dict(self.row, command=command))
            self.assertEqual(result["status"], "clarify")
            self.assertNotIn("command", result)

    def test_no_labels_or_private_fields_sent(self):
        case = dict(text="夜色", expected="标准答案", photo="私人照片", key="密钥", group="开发组")
        body = {"status": "completed", "usage": {"total_tokens": 32}, "output": [
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps({"plans": [self.row]})}]}]}
        with patch("portrait_studio.adviser._post", return_value=(body, self.usage.copy())) as api:
            ask("openai", [case])
            payload = api.call_args.args[1]
            self.assertFalse(payload["store"])
            self.assertEqual(json.loads(payload["input"]), [{"id": 0, "text": "夜色", "previous": ""}])
            self.assertNotIn("日落余晖", payload["instructions"])
        with patch("portrait_studio.adviser._gemini", return_value=(
                json.dumps({"plans": [self.row]}), dict(self.usage, model=MODELS["gemini"]))) as gemini:
            ask("gemini", [case], benchmark=True)
            self.assertEqual(gemini.call_args.args[1], payload["input"])
            self.assertIn("日落余晖", gemini.call_args.args[0])

    def test_strict_and_compatible_are_different(self):
        case = next(c for c in cases() if c["text"].startswith("不要紫色，"))
        revised = case["previous"].replace("藤紫配杏黄", "松绿配杏黄")
        result = score(case, dict(self.row, command=revised))
        self.assertFalse(result["match"])
        self.assertTrue(result["compatible"])
        self.assertEqual(result["result"]["changed"], ["palette"])
        for bad in (revised.replace("松绿", "藤紫"), revised.replace("杏黄", "藤紫"), revised.replace("浓彩", "淡彩")):
            self.assertFalse(score(case, dict(self.row, command=bad))["compatible"])

    def test_malformed_or_swapped_responses(self):
        for row in (dict(self.row, id=True), dict(self.row, id=2), dict(self.row, file="x"),
                    dict(self.row, pair="未知"), dict(self.row, command=None)):
            with self.assertRaises(ValueError):
                validate_batch([row], 1)
        with self.assertRaises(ValueError):
            validate_usage("openai", dict(self.usage, total_tokens=1))
        data = dict(provider="openai", protocol=protocol(), usage=[self.usage],
                    answers=[dict(self.row, id=i) for i in range(5)])
        validate_record(data)
        with self.assertRaises(ValueError):
            validate_record(dict(data, provider="gemini"))
        batch = questions(cases()[:1])
        answers = [dict(name=q["name"], type="refusal") for q in batch]
        self.assertEqual(read(batch, answers)[0]["scope"], "拒答")
        with self.assertRaises(ValueError):
            read(batch, answers[::-1])


class QuietTest(unittest.TestCase):
    def test_unselected_colors_do_not_bleed(self):
        rng = np.random.default_rng(42)
        mask = rng.random((50, 40)) > .2
        pixels = rng.integers(256, size=(50, 40, 3), dtype=np.uint8)
        pixels[mask] = [17, 80, 213]
        np.testing.assert_array_equal(backdrop(pixels, mask, "quiet"), pixels)
        self.assertIsNone(emphasis(pixels, mask, mask))
        self.assertIsNone(emphasis(pixels, mask, np.zeros_like(mask)))

    def test_background_is_independent_and_reversible(self):
        c = synthetic()
        y, x = np.indices(c.hair.shape)
        c.base[~c.hair] = np.where(((x+y) % 14 < 7)[~c.hair, None], 215, 50)
        with TemporaryDirectory() as tmp:
            studio = Studio.create(Path(tmp)/"work", replace(c, background=~c.hair, source={
                "frame_id": "test", "region_source": "manual"}))
            app = Workshop(Path(tmp))
            result = app.feedback("work", 0)
            bubble = next(s for s in result["suggestions"] if "安静" in s["text"])
            self.assertLess(bubble["emphasis"]["paper"], result["emphasis"]["paper"])
            self.assertIsNone(studio.status()["pending"])
            proposal = app.preview("work", 0, bubble["text"])
            self.assertEqual(proposal["candidate"]["checks"], bubble["checks"])
            studio.confirm(proposal["candidate"]["id"])
            after = Studio(studio.root).current_image()
            fixed = c.lock | c.hair
            np.testing.assert_array_equal(after[fixed], c.base[fixed])
            studio.undo()
            np.testing.assert_array_equal(studio.current_image(), c.base)
            studio.confirm(studio.preview_text("背景换成薄荷绿", 0)["id"])
            error = app.preview("work", 2, "背景简洁一点")
            self.assertEqual(error["reason"], "existing_background")
