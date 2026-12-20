"""离线核对画法选择、逐项覆盖、起稿响应与对照分母。"""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from portrait_studio.application import Workshop, advise
from portrait_studio.art import Direction, LOOKS, PIGMENTS
from portrait_studio.commands import compile_request
from portrait_studio.language import signature
from scripts.evaluate_art import CONTROLS, PAIRS, compare, summarize


class ArtTest(unittest.TestCase):
    def test_names_expand_and_explicit_words_override_only_one_field(self):
        for title, command in Workshop.styles()["looks"].items():
            with self.subTest(title=title):
                self.assertEqual(compile_request("请画一张"+title, 0), compile_request(command, 0))
        req = compile_request("暮色水彩，颜色淡一点、靛蓝配杏黄，突出人物，头发画八十笔，眼睛不要动", 0)
        self.assertEqual(req.direction, Direction("靛蓝配杏黄", "full", "muted", "strong",
                                                  focus="portrait", texture="wet"))
        self.assertTrue(req.protect_eyes)
        self.assertEqual(req.operations[0].value, 80)
        suggestion = advise(None, 0, "画一幅暮色水彩，不要太鲜艳")
        self.assertEqual(suggestion["source"], "rules")
        self.assertIn("全画降低色彩浓度。", suggestion["design"])
        self.assertTrue(suggestion["review"])

    def test_all_two_color_orders_and_old_storage(self):
        signatures = set()
        for first in PIGMENTS:
            for second in PIGMENTS:
                if first != second:
                    signatures.add(signature(compile_request(f"漫画，{first}配{second}", 0)))
        self.assertEqual(len(signatures), len(PIGMENTS)*(len(PIGMENTS)-1))
        self.assertEqual(Direction("warm").record(), (2, {"palette": "warm", "paper": None}))
        self.assertEqual(Direction(contrast="strong").record(), (3, {"contrast": "strong"}))
        self.assertNotEqual(signature(compile_request("晴空漫画", 0)),
                            signature(compile_request("晴空漫画，强化细节", 0)))

    def test_no_partial_or_online_substitution(self):
        with patch("portrait_studio.language._post", side_effect=AssertionError("不能发给在线改写")):
            for text in ("素描，青蓝冷调", "素描，浓彩", "漫画，杏黄配杏黄", "雨林水彩，靛蓝配未知",
                         "霓虹漫画，交叉排线", "水彩，网点底", "晴空漫画，浓彩，淡彩",
                         "晨雾素描，明暗柔和，明暗分明", "炭笔素描，突出人物",
                         "雨林水彩，不要简化细节", "复古彩漫，背景留白", "简化细节，头发画20笔",
                         "花信水彩，人物不动", "水彩，浓彩，改变发型", "高对比漫画，淡彩，删掉耳环"):
                with self.subTest(text=text), self.assertRaises(ValueError):
                    advise(None, 0, text, online=True)

    def test_contrasts_are_single_field_and_missing_pairs_are_absent(self):
        for key, (a, b) in PAIRS.items():
            left, right = [compile_request(CONTROLS[k], 0) for k in (a, b)]
            self.assertEqual(left.style, right.style)
            assert left.direction and right.direction
            x, y = left.direction.settings(), right.direction.settings()
            changed = {k for k in x.keys() | y.keys() if x.get(k) != y.get(k)}
            self.assertEqual(changed, {"texture" if key in ("grain", "rays", "dry") else key})
        data = summarize([], {"person1": {"focus": [30, 45]}, "person2": {}})
        self.assertEqual(data["effects"]["focus"], {"n": 1, "mean": [30, 45], "positive": 1})
        self.assertIsNone(data["effects"]["dry"]["mean"])


@unittest.skipUnless(find_spec("cv2") and find_spec("torch"), "需要 media 可选依赖")
class RenderingTest(unittest.TestCase):
    def test_distinct_repeatable_images_and_intended_directions(self):
        from portrait_studio.media import composition, prompt_for
        y, x = np.indices((480, 384))
        fg = (x > 80) & (x < 304)
        rgb = np.stack([x % 190+40, y % 160+60, (x+y) % 140+80], axis=-1).astype(np.uint8)
        photo = Image.fromarray(rgb)
        draft = Image.fromarray(np.where(fg, 140+60*np.sin(x/4), 255).astype(np.uint8)).convert("RGB")
        labels = fg.astype(np.uint8)

        def compose(text):
            request = compile_request(text, 0)
            assert request.style
            recipe, im = composition(request.style, photo, draft, labels, direction=request.direction)
            return im, prompt_for(recipe, request.direction)

        looks = [compose(title)[0] for title in LOOKS]
        self.assertEqual(len({im.tobytes() for im in looks}), len(LOOKS))
        for title, im in zip(LOOKS, looks, strict=True):
            self.assertEqual(im.tobytes(), compose(title)[0].tobytes())
        inputs = {k: compose(t) for k, t in CONTROLS.items()}
        for a, b in PAIRS.values():
            self.assertEqual(inputs[a][1], inputs[b][1])
        pairs = {k: (im, im) for k, (im, _) in inputs.items()}
        values = compare(pairs, fg, ~fg)
        for key in ("detail", "contrast", "chroma", "focus"):
            self.assertGreater(values[key][0], 0)
        for key in ("grain", "dry", "rays"):
            self.assertAlmostEqual(values[key], 1)
        np.testing.assert_array_equal(np.asarray(inputs["poster"][0])[:, 100:280],
                                      np.asarray(inputs["focus"][0])[:, 100:280])
