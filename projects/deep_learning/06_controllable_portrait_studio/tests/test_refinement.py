"""S5 的数值和授权边界。小型合成画布，不依赖模型资产。"""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from portrait_studio.application import Workshop
from portrait_studio.assets import Canvas, synthetic
from portrait_studio.commands import compile_request
from portrait_studio.planning import Refusal
from portrait_studio.studio import Studio


QUIET = "背景安静一点，人物不动，眼睛不要动"


def paper() -> Canvas:
    c = synthetic()
    _, x = np.indices(c.lock.shape)
    outside = ~c.hair & ~c.lock
    c.base[outside] = np.where((x[outside] % 12 < 6)[:, None], 45, 210)
    return replace(c, background=outside & (x < 160), paper_candidate=outside & (x >= 160),
                   source={"frame_id": "demo", "region_source": "manual"})


class ReviewTest(unittest.TestCase):
    def test_default_scope_then_one_reviewed_operation(self):
        with TemporaryDirectory() as t:
            root = Path(t)
            c = paper()
            assert c.paper_candidate is not None and c.background is not None
            app = Workshop(root)
            work = Studio.create(root/"art", c)
            normal, pixels = work.trial(compile_request(QUIET, 0))
            np.testing.assert_array_equal(pixels[~c.background], c.base[~c.background])
            token, _ = app.paper_review("art", 0)
            self.assertIsNone(work.status()["pending"])
            for text, key in [(QUIET, "stale"), ("背景留白，眼睛不要动", token), ("背景安静一点", token)]:
                self.assertEqual(app.preview("art", 0, text, review_id=key)["reason"], "stale_region")
            edit = app.preview("art", 0, QUIET, review_id=token)["candidate"]
            self.assertGreater(edit["checks"]["inside"], normal["checks"]["inside"])
            self.assertEqual(edit["checks"]["outside"] + edit["checks"]["protected"], 0)
            app.confirm("art", edit["id"])
            reviewed = Studio(work.root).current_image()
            fixed = ~c.background & ~c.paper_candidate
            np.testing.assert_array_equal(reviewed[fixed], c.base[fixed])
            self.assertFalse(app.inspect("art")["can_review_paper"])
            self.assertEqual(app.preview("art", 1, "背景留白")["reason"], "existing_background")
            add = app.preview("art", 1, "头发画20笔，背景不变")["candidate"]
            app.confirm("art", add["id"])
            np.testing.assert_array_equal(work.current_image()[~c.hair], reviewed[~c.hair])
            app.undo("art", 2)
            restore = app.preview("art", 1, "恢复原背景")["candidate"]
            app.confirm("art", restore["id"])
            np.testing.assert_array_equal(work.current_image(), c.base)
            self.assertEqual(app.preview("art", 3, QUIET, review_id=token)["reason"], "stale_region")
            (work.root/"paper-candidate.png").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "校验"):
                Studio(work.root)

    def test_no_implicit_expansion(self):
        c = paper()
        for mask in (c.lock, c.hair, c.background, np.zeros_like(c.hair)):
            with self.assertRaises(ValueError):
                replace(c, paper_candidate=mask)
        with TemporaryDirectory() as t:
            work = Studio.create(Path(t)/"legacy", replace(c, paper_candidate=None))
            with self.assertRaises(Refusal):
                work.paper_review(0)


@unittest.skipUnless(find_spec("torch") and find_spec("cv2"), "需要 media")
class RefinementTest(unittest.TestCase):
    @staticmethod
    def eyes():
        labels = np.ones((480, 384), dtype=np.uint8)
        labels[235:245, 130:150] = 4
        labels[235:245, 230:250] = 5
        return labels

    def test_pair_preserves_outside_and_refuses_uncertain(self):
        from portrait_studio.refinement import eye_band, fuse_eyes

        labels = self.eyes()
        band = eye_band(labels)
        a = Image.new("RGB", band.size, "white")
        b = Image.new("RGB", band.size, "black")
        result = np.asarray(fuse_eyes(a, b, band))
        self.assertTrue((result[np.asarray(band) == 0] == 255).all())
        self.assertTrue((result[240, 140:240] == 0).all())
        for invalid in (np.zeros_like(labels), np.where(labels == 4, 3, labels),
                        np.where(labels == 4, 1, labels)):
            with self.assertRaises(ValueError):
                eye_band(invalid)

    def test_no_fallback_after_filter(self):
        from portrait_studio.paint import Painter, Prepared

        image = Image.new("RGB", (384, 480), "white")
        frame = Prepared(image, image, self.eyes(), {"frame_id": "test", "split": "val"})
        request = compile_request("柔和素描", 0)
        painter = Mock(pipe=object())
        with TemporaryDirectory() as t:
            dest = Path(t)/"new"
            for results in ([None], [image, None]):
                with patch("portrait_studio.media.generate", side_effect=results) as generate:
                    self.assertTrue(Painter.paint(painter, frame, request, dest, protect_structure=True)["filtered"])
                    self.assertEqual(generate.call_count, len(results))
                    self.assertFalse(dest.exists())
            with self.assertRaisesRegex(ValueError, "仅用于素描"):
                Painter.paint(painter, frame, compile_request("水彩", 0), dest, protect_structure=True)

    def test_dot_evidence_rejects_flat_and_isolated_regions(self):
        from portrait_studio.art import Direction, color_pair
        from portrait_studio.media import _comic_paper
        from portrait_studio.refinement import review_paper

        d = Direction(palette="靛蓝配杏黄", texture="dots")
        y, x = np.indices((480, 384))
        grid = _comic_paper(x, y, "dots")
        ink = np.where(grid[..., None], *color_pair("靛蓝配杏黄")).astype(np.uint8)
        labels = np.zeros_like(x, np.uint8)
        labels[180:350, 90:275] = 1
        labels[220:310, 140:220] = 0
        trusted, lock = y < 12, x < 30
        direct = np.full_like(labels, 14)
        direct[35:55, 90:150] = 13

        def candidate(pixels):
            return review_paper(Image.fromarray(pixels), d, labels, labels, direct, trusted, lock)

        extra = candidate(ink)
        self.assertTrue(extra[100, 100])
        self.assertFalse(extra[250, 170] or extra[38, 123])
        self.assertFalse((extra & (lock | trusted | (labels > 0))).any())
        self.assertFalse(candidate(np.full_like(ink, 128)).any())
        self.assertFalse(candidate(255-ink).any())
