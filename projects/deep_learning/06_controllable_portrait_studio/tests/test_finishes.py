"""局部设计不等于全局改画风；只测离线合成画布，无需外部服务或真人数据。"""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from portrait_studio.assets import Canvas, synthetic
from portrait_studio.commands import compile_request
from portrait_studio.finish import design, paint_finish
from portrait_studio.language import Context, Query, suggest
from portrait_studio.planning import Layer, Plan, apply
from portrait_studio.studio import Studio
from scripts.check_glaze import compare_width
from scripts.check_shapes import supplement
from scripts.evaluate_shapes import composite


class DesignTest(unittest.TestCase):
    def test_goals_and_counts_are_different(self) -> None:
        for text, action, value, target in (
            ("头发密一点", "fullness", 1, "hair.finish"),
            ("让头发更浓密", "fullness", 2, "hair.finish"),
            ("头发画密一点", "fullness", 1, "hair.finish"),
            ("给头发加点光泽", "shine", 1, "hair.finish"),
            ("给头发顺着发束加一点金色的反光", "gold", 1, "hair.finish"),
            ("头发明显有层次，发型不变", "depth", 2, "hair.finish"),
            ("头发的排线密一点", "add", 20, "hair.overlay"),
            ("头发加八笔", "add", 8, "hair.overlay"),
            ("只把头发画成水彩罩染", "glaze", 2, "hair.finish"),
        ):
            with self.subTest(text=text):
                request = compile_request(text, 3)
                self.assertIsNone(request.style)
                self.assertEqual(request.operations, (Plan(3, action, value, target),))
        self.assertEqual(design("glaze", 2, "pencil").medium, "watercolor")
        self.assertEqual(design("shine", 1, "comic").medium, "comic")
        self.assertEqual(design("gold", 1, "pencil"), design("shine", 1, "comic"))
        for op, value in (("depth", 3), ("depth", True), ("fullness", -1), ("clear", 0)):
            with self.assertRaises(ValueError):
                apply(Plan(0, op, value, "hair.finish"), Layer(), 480)

    def test_no_silent_conversion_of_shape_or_unsupported_requests(self) -> None:
        with patch("portrait_studio.language._post", side_effect=AssertionError("不应调用网络")):
            for text in ("头发变长", "发丝变卷一点", "改成大波浪", "给左边发束加高光",
                         "不要给头发加高光", "头发有光泽，人物不动", "头发更有层次，头发更密",
                         "头发有层次，浓淡不变", "头发更密，衣服换成蓝色", "背景留白，头发留到下巴"):
                with self.subTest(text=text), self.assertRaises(ValueError):
                    suggest(Query(text, Context(False, 80, 480), 2), online=True)
            q = Query("去掉发束效果", Context(False, 0, 480), 1)
            with self.assertRaises(ValueError):
                suggest(q, online=True)
            self.assertEqual(suggest(q, online=True, current_finish="glaze")["source"], "rules")

    def test_finish_can_be_cleared_without_losing_other_edits(self) -> None:
        canvas = synthetic()
        canvas = replace(canvas, source={"frame_id": "test", "region_source": "manual", "medium": "pencil"},
                         background=~canvas.hair)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"work"
            studio = Studio.create(root, canvas)
            first = studio.preview_text("头发画40笔，背景留白", 0)
            studio.confirm(first["id"])
            start = studio.current_image()
            bank = (root/"bank.json").read_bytes()
            pending = studio.preview_text("只把头发画成水彩罩染，笔数不变，眼睛不要动", 1)
            self.assertEqual(pending["design"]["medium"], "watercolor")
            self.assertEqual(pending["layer"]["count"], 40)
            with self.assertRaises(ValueError):
                studio.preview_text("头发更浓密，背景改成浅蓝色，头发再加999笔", 1)
            self.assertEqual(studio.status()["pending"], pending)
            rev = studio.confirm(pending["id"])
            reopened = Studio(root)
            painted = reopened.current_image()
            fixed = ~canvas.hair | canvas.lock
            np.testing.assert_array_equal(painted[fixed], start[fixed])
            self.assertTrue(np.any(painted != start))
            self.assertEqual(reopened.canvas.source["medium"], "pencil")
            thinner = reopened.preview_text("画细35%，去掉发束效果", rev)
            reopened.confirm(thinner["id"])
            expected = reopened.current_image()
            self.assertEqual(reopened.undo(), rev)
            np.testing.assert_array_equal(reopened.current_image(), painted)
            reopened.checkout(1)
            direct = reopened.preview_text("画细35%", 1)
            reopened.confirm(direct["id"])
            np.testing.assert_array_equal(reopened.current_image(), expected)
            self.assertEqual((root/"bank.json").read_bytes(), bank)

    def test_glaze_comparison_uses_separate_versions_and_leaves_source_alone(self) -> None:
        c = synthetic()
        c = replace(c, source={"frame_id": "test", "region_source": "manual", "medium": "pencil"},
                    background=~c.hair)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"work"
            studio = Studio.create(root, c)
            studio.confirm(studio.preview_text("头发画40笔，背景留白", 0)["id"])
            studio.confirm(studio.preview_text("头发加20笔", 1)["id"])
            before = studio.index.read_bytes()
            row = compare_width(root)
            self.assertEqual(row["pens"], 40)
            self.assertNotEqual(row["glaze"]["pixels"], row["thin"]["pixels"])
            self.assertNotEqual(row["clear"]["pixels"], row["original"])
            self.assertEqual(row["clear"]["pixels"], row["direct"]["pixels"])
            self.assertEqual(studio.index.read_bytes(), before)

    def test_little_headroom_does_not_turn_density_into_shine(self) -> None:
        base = np.zeros((64, 72, 3), dtype=np.uint8)
        mask = np.ones(base.shape[:2], dtype=bool)
        with tempfile.TemporaryDirectory() as tmp:
            studio = Studio.create(Path(tmp)/"work", Canvas(base, mask, ~mask,
                                   {"frame_id": "ink", "medium": "comic"}), min_strokes=0)
            preview = studio.preview_text("头发更有层次", 0)
            with self.assertRaisesRegex(ValueError, "不足以"):
                studio.preview_text("头发更密", 0)
            self.assertEqual(studio.status()["pending"], preview)
            with Image.open(studio.root/"preview.png") as im:
                self.assertTrue(np.asarray(im).any())

    def test_same_fields_different_materials_and_strengths(self) -> None:
        c = synthetic()
        m = c.hair & ~c.lock
        variants = []
        for medium in ("pencil", "watercolor", "comic"):
            a, b = [paint_finish(c.base, m, design("depth", degree, medium)) for degree in (1, 2)]
            np.testing.assert_array_equal(b[~m], c.base[~m])
            self.assertGreater(np.abs(b.astype(float)-c.base).mean(), np.abs(a.astype(float)-c.base).mean())
            self.assertTrue(all(np.any(other != b) for other in variants))
            variants.append(b)
            densified = paint_finish(c.base, m, design("fullness", 2, medium))
            self.assertTrue(np.all(densified <= c.base))

    def test_redraw_guide_cannot_unlock_or_add_unpainted_pixels(self) -> None:
        original = np.full((32, 32, 3), 80, np.uint8)
        sketch = original.copy()
        sketch[:20] = 50
        allowed = np.indices((32, 32))[1] < 24
        lock = np.zeros_like(allowed)
        lock[6:9] = True
        gray = sketch[..., 0].copy()
        gray[:4] = 200
        extra = supplement(allowed, lock, original, sketch, gray)
        self.assertTrue(extra[14, 12])
        self.assertFalse(extra[20:].any() or extra[:4].any() or extra[lock | ~allowed].any())

    @unittest.skipUnless(find_spec("cv2"), "需要 media 可选依赖")
    def test_diffusion_context_is_not_writable(self) -> None:
        c = synthetic()
        result = composite(c.base, np.zeros_like(c.base), c.hair, c.lock)
        fixed = ~c.hair | c.lock
        np.testing.assert_array_equal(result[fixed], c.base[fixed])
        self.assertTrue((result[~fixed] != c.base[~fixed]).any())
