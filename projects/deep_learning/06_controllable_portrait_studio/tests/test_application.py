"""不读取人像或预训练权重。检查设计、只读气泡、版本及条件对照。"""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from portrait_studio.application import Workshop, advise, explain
from portrait_studio.assets import Canvas, synthetic
from portrait_studio.commands import Direction, compile_request
from portrait_studio.studio import Studio
from scripts.evaluate_direction import measures, paired


class ApplicationTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.app = Workshop(self.root)

    def test_controls_are_new_work_only(self) -> None:
        a = compile_request("层次水彩，秋日暖调，多留白，头发画80笔，眼睛不要动", 0)
        self.assertEqual(a.direction, Direction("warm", "open"))
        self.assertIn("人物暗部", explain(a)[1])
        self.assertEqual(a.operations[0].value, 80)
        self.assertIsNone(compile_request("彩漫，背景偏冷一点", 0).direction)
        self.assertEqual(compile_request("漫画，色块铺满，青蓝冷调", 0).direction, Direction("cool", "full"))
        with patch("portrait_studio.language._post", side_effect=AssertionError("不能改写")):
            for text in ("冷色调", "再加20笔，多留白", "素描，冷色调", "漫画，冷色调，暖色调",
                         "水彩，多留白，铺满底色", "漫画，冷色调，背景留白", "彩漫，不要暖色调",
                         "层次水彩，秋日暖调，改变嘴角", "漫画，冷色调，人物不动"):
                with self.subTest(text=text), self.assertRaises(ValueError):
                    advise(None, 0, text, online=True)

    def test_checked_options_do_not_replace_pending(self) -> None:
        base = np.zeros((64, 72, 3), dtype=np.uint8)
        mask = np.ones(base.shape[:2], dtype=bool)
        mask[20:24] = False
        studio = Studio.create(self.root/"ink", Canvas(base, mask, ~mask, {
            "frame_id": "black", "medium": "comic", "region_source": "manual",
        }), min_strokes=0)
        pending = self.app.preview("ink", 0, "头发更有层次")["candidate"]
        files = [studio.root/n for n in ("project.json", "preview.png", "diff.png")]
        saved = [p.read_bytes() for p in files]
        msg = self.app.preview("ink", 0, "头发更浓密，眼睛不要动")
        self.assertEqual(msg["reason"], "tonal_range")
        self.assertEqual(msg["suggestions"], ["头发更有层次，背景不变，眼睛不要动"])
        self.assertEqual(self.app.inspect("ink")["suggestions"], ["头发更有层次"])
        self.assertEqual([p.read_bytes() for p in files], saved)
        self.app.confirm("ink", pending["id"])
        self.assertEqual(self.app.preview("ink", 0, "头发更浓密")["reason"], "stale_revision")
        self.assertEqual(self.app.preview("ink", 1, "头发更浓密")["suggestions"], [])

    def test_version_lifecycle_and_boundaries(self) -> None:
        c = synthetic()
        Studio.create(self.root/"paper", replace(c, background=~c.hair))
        for name in ("../paper", "a/b", ".", "x\\y", "D:mock"):
            with self.assertRaises(ValueError):
                self.app.inspect(name)
        self.assertEqual(self.app.preview("paper", 0, "画细35%")["reason"], "missing_layer")
        self.assertEqual(self.app.preview("paper", 0, "刘海细一点")["status"], "clarify")
        self.assertEqual(self.app.preview("paper", 0, "水彩，暖色调")["reason"], "new_artwork")
        a = self.app.preview("paper", 0, "头发画20笔")["candidate"]["id"]
        b = self.app.preview("paper", 0, "头发画40笔")["candidate"]["id"]
        with self.assertRaises(ValueError):
            self.app.image("paper", candidate=a)
        expected = np.any(np.asarray(self.app.image("paper", candidate=b)) != c.base, axis=2)
        np.testing.assert_array_equal(np.asarray(self.app.image("paper", candidate=b, diff=True)), expected)
        with self.assertRaises(ValueError):
            self.app.confirm("paper", a)
        self.assertEqual(self.app.confirm("paper", b), {"confirmed": 1, "current": 1})
        with self.assertRaises(ValueError):
            self.app.undo("paper", 0)
        self.assertEqual(self.app.undo("paper", 1), 0)
        self.assertEqual(self.app.confirm("paper", b), {"confirmed": 1, "current": 0})
        self.app.release_frame()
        with self.assertRaisesRegex(ValueError, "定格"):
            self.app.create("new", "stale", "画一张水彩")

    def test_paired_people_not_successful_images(self) -> None:
        rows = []
        for frame, paper, delta in (("a", "open", 4), ("a", "full", 8), ("b", "open", -2)):
            for palette in ("warm", "cool"):
                measures_ = {"warmth": delta if palette == "warm" else 0}
                rows.append(dict(frame=frame, palette=palette, paper=paper, filtered=False,
                                 initial=measures_, final=measures_))
        rows.append(dict(frame="b", palette="cool", paper="full", filtered=True))
        result = paired(rows, "palette")
        self.assertEqual((result["pairs"], result["people"], result["positive"]), (3, 2, 1))
        self.assertEqual(result["initial_final"], [2, 2])
        self.assertIsNone(paired([], "paper")["initial_final"])
        self.assertEqual(measures(Image.new("RGB", (2, 2), (255, 30, 0)), np.ones((2, 2), bool)),
                         {"warmth": 255, "white": 0})


@unittest.skipUnless(find_spec("cv2") and find_spec("torch"), "需要 media 可选依赖")
class CaptureTest(unittest.TestCase):
    def test_geometry_and_padding(self) -> None:
        from portrait_studio.capture import Capture, alignment
        eyes = np.array([[30., 40.], [120., 52.]])
        points = np.column_stack((eyes, [1, 1]))
        np.testing.assert_allclose(points @ alignment(eyes).T, [[142, 242], [242, 242]])
        for bad in (eyes*0.1, eyes[::-1], np.full_like(eyes, np.nan)):
            with self.assertRaises(ValueError):
                alignment(bad)
        frame = Capture(Image.new("RGB", (384, 480)), {})
        x = frame.tensor().numpy()
        self.assertEqual(x.shape, (1, 3, 256, 256))
        self.assertTrue((x[..., 26:-26] == -1).all())
        self.assertTrue((x[..., :26] == 1).all() and (x[..., -26:] == 1).all())

    def test_semantic_background_does_not_remove_blue_foreground(self) -> None:
        from portrait_studio import media
        photo = Image.new("RGB", (384, 480), (16, 70, 215))
        gray = Image.new("RGB", photo.size, (140, 140, 140))
        labels = np.zeros((480, 384), dtype="uint8")
        labels[:, 100:280] = 18
        warm, cool = Direction("warm", "full"), Direction("cool", "full")
        recipe, a = media.composition("comic", photo, gray, labels, direction=warm)
        _, b = media.composition("comic", photo, gray, labels, direction=cool)
        self.assertEqual(a.getpixel((200, 200)), b.getpixel((200, 200)))
        self.assertNotEqual(a.getpixel((20, 20)), b.getpixel((20, 20)))
        self.assertEqual(media.prompt_for(recipe, warm), media.prompt_for(recipe, cool))
        self.assertEqual(media.prompt_for(recipe, None), media.PROMPTS["comic"])
        _, opened = media.composition("comic", photo, gray, labels, direction=Direction("warm", "open"))
        self.assertEqual(opened.getpixel((20, 440)), (255, 255, 255))
        self.assertNotEqual(a.getpixel((20, 440)), (255, 255, 255))
