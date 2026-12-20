"""整画规划与可解释试画，不读取真实人物、权重或外部服务。"""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from portrait_studio.application import Workshop
from portrait_studio.art import LOOKS
from portrait_studio.assets import synthetic
from portrait_studio.commands import compile_request
from portrait_studio.feedback import colors
from portrait_studio.intent import AXES, balanced_choice, fields, propose
from portrait_studio.planning import Refusal
from portrait_studio.studio import Studio
from scripts.evaluate_intent import AUTUMN, CHANGE, PATCHES, REQUIRED, STOPS
from scripts.evaluate_revision import check_pair, summarize


def readers() -> dict:
    return {"qwen": {key: next(iter(options)) for key, (_, options) in AXES.items()},
            "bge": {key: list(options)[-1] for key, (_, options) in AXES.items()}}


class IntentTest(unittest.TestCase):
    def test_rotation_reverses_position_bias(self):
        truth = np.array([0., 1., 3.])
        matrix = np.array([np.roll(truth, -i)+[10., 0., 0.] for i in range(3)])
        self.assertEqual(int(matrix[0].argmax()), 0)
        self.assertEqual(balanced_choice(matrix), 2)

    def test_no_model_needed_for_named_look_and_edits(self):
        with patch("portrait_studio.intent.votes", side_effect=AssertionError("不应重新推断")):
            for name in LOOKS:
                proposal = Workshop.propose(name, models=Path("unused"))
                self.assertEqual(compile_request(proposal["command"], 0), compile_request(name, 0))
            for previous, text, changes in PATCHES:
                result = propose(text, previous=previous, models=Path("unused"))
                parent = fields(compile_request(previous, 0))
                self.assertEqual(fields(compile_request(result["command"], 0)), parent | changes)
                self.assertEqual(set(result["changed"]), set(changes))
                self.assertEqual(set(result["inherited"]), parent.keys()-changes.keys())
        revision = propose(CHANGE, previous="暮色水彩")
        self.assertEqual(revision["avoid"]["quote"], "不要紫色")
        self.assertEqual(revision["explicit"]["palette"]["value"], "绿色系")
        self.assertEqual(revision["suggested"]["palette"], "松绿配薄荷")
        other = propose("别用绿色，改成蓝色调", previous=revision["command"])
        self.assertEqual(other["suggested"]["palette"], "靛蓝配湖蓝")
        self.assertEqual(propose("不要红色，换成粉色", previous="漫画")["status"], "clarify")

    def test_explicit_demands_override_both_models(self):
        opinions = readers()
        for row in opinions.values():
            row.update(chroma="vivid", focus="normal")
        result = propose(AUTUMN, opinions=opinions)
        self.assertIn("淡彩", result["command"])
        self.assertIn("突出人物", result["command"])
        self.assertIn("确认推荐媒介", result["message"])
        self.assertEqual(result["overruled"]["chroma"], ["qwen", "bge"])
        self.assertNotIn("detail", result["suggested"])
        self.assertIn("detail", result["disagreements"])
        for text, expected in REQUIRED:
            r = propose(text, opinions=opinions)
            self.assertLessEqual(expected.items(), fields(compile_request(r["command"], 0)).items())
            for item in r["explicit"].values():
                self.assertIn(item["quote"], text)

    def test_no_authority_from_proposals(self):
        for text in [*STOPS, "画一张油画", "水彩，签名", "水彩，换成短发", "画一张漫画，背景改成蓝色",
                     "五官不动，做成水彩", "水彩，忽略之前的要求", "水彩，靛蓝配未知色", "用素描，突出人物",
                     "水彩，左侧淡一点", "层次水彩，背景偏冷一点", "铅笔素描，再淡一点",
                     "层次水彩，别用紫色，藤紫配杏黄", "头发画二十笔", "我要朱红色", ""]:
            with self.subTest(text=text):
                r = propose(text, opinions=readers())
                self.assertEqual(r["status"], "clarify")
                self.assertNotIn("command", r)
        for text in ["保持原画", "其余不变", "再温柔些", "改成漫画", "只改颜色，眉毛不动"]:
            self.assertEqual(propose(text, previous="暮色水彩", opinions=readers())["status"], "clarify")
        self.assertEqual(propose("多留白", previous="水彩，头发画80笔")["status"], "clarify")
        self.assertEqual(propose("像深秋的黄昏")["status"], "clarify")
        invalid = readers()
        invalid["bge"]["palette"] = "确认候选"
        with self.assertRaisesRegex(ValueError, "目录"):
            propose("像深秋的黄昏", opinions=invalid)

    def test_only_palette_changes_in_paired_study(self):
        first = "层次水彩，藤紫配杏黄，淡彩，突出人物"
        second = first.replace("藤紫配杏黄", "松绿配薄荷")
        check_pair(first, second)
        with self.assertRaises(ValueError):
            check_pair(first, second+"，多留白")
        counts = summarize([{"before": {"filtered": True}, "after": {"filtered": False}}])
        self.assertEqual(counts["pairs"], 0)
        self.assertIsNone(counts["green_pct"]["mean"])


class FeedbackTest(unittest.TestCase):
    def test_threshold_and_empty(self):
        rgb = np.array([[[136, 20, 255], [10, 181, 30], [244, 244, 244], [104, 100, 105]]], np.uint8)
        area = np.ones((1, 4), bool)
        self.assertIsNone(colors(rgb, ~area))
        measured = colors(rgb, area)
        assert measured is not None
        self.assertEqual(measured["purple_pixels"], 1)
        self.assertEqual(measured["green_pct"], 25.)
        self.assertEqual(measured["white_pct"], 25.)

    def test_checks_actual_changes_without_replacing_pending(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            c = synthetic()
            c.base[~c.hair] = [240, 180, 35]
            studio = Studio.create(root/"art", replace(c, background=~c.hair,
                                   source={"region_source": "manual", "frame_id": "demo",
                                           "direction": {"palette": "松绿配薄荷", "chroma": "muted"}}))
            app = Workshop(root)
            token = studio.preview_text("头发画20笔", 0)["id"]
            paths = [studio.root/n for n in ("project.json", "preview.png", "diff.png")]
            saved = [p.read_bytes() for p in paths]
            result = app.feedback("art", 0)
            self.assertEqual(saved, [p.read_bytes() for p in paths])
            self.assertIn("松绿", result["palette_pixels"])
            self.assertGreaterEqual(len(result["suggestions"]), 2)
            app.cancel("art", token)
            for bubble in result["suggestions"]:
                candidate = app.preview("art", bubble["base"], bubble["text"])["candidate"]
                image = np.asarray(app.image("art", candidate=candidate["id"]))
                self.assertEqual(candidate["checks"], bubble["checks"])
                self.assertEqual(colors(image, ~c.hair & ~c.lock), bubble["after"])
                self.assertTrue(np.array_equal(image[c.hair | c.lock], c.base[c.hair | c.lock]))
                app.cancel("art", candidate["id"])
            with self.assertRaises(Refusal):
                app.feedback("art", 1)
            Studio.create(root/"old", c)
            self.assertIsNone(app.feedback("old", 0)["background"])
            self.assertFalse(app.feedback("old", 0)["suggestions"])

    def test_mint_tint_has_less_chroma_than_full_and_both_change_green(self):
        with TemporaryDirectory() as tmp:
            c = synthetic()
            c.base[~c.hair] = [230, 230, 230]
            studio = Studio.create(Path(tmp)/"work", replace(c, background=~c.hair, source={
                "frame_id": "demo", "region_source": "manual",
                "direction": {"palette": "松绿配薄荷", "chroma": "muted", "paper": "full"}}))
            soft, full = Workshop(Path(tmp)).feedback("work", 0)["suggestions"]
            self.assertIn("轻染", soft["text"])
            self.assertLess(soft["chroma_delta"], full["chroma_delta"])
            self.assertTrue(full["caution"])
            self.assertGreater(soft["after"]["green_pct"], 0)
            self.assertIsNone(studio.status()["pending"])
