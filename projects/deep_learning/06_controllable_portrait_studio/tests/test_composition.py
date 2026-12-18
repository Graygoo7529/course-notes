"""中文开发用例，不是冻结语言测试集。"""

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from portrait_studio.assets import synthetic
from portrait_studio.commands import compile_request
from portrait_studio.drawing import Stroke, render, scale_width
from portrait_studio.paths import connections, join, render_profiles
from portrait_studio.studio import Studio
from scripts.check_regions import compare, paired_medians
from scripts.evaluate_poster import propose_paper


class LanguageTest(unittest.TestCase):
    def test_development_requests(self) -> None:
        # 只标注用户说出的变化；局部动作顺序保持不变。
        cases = [
            ("请帮我画一张铅笔素描", "pencil", []),
            ("换成透明水彩，背景偏暖一点", "watercolor", [("warm", 1)]),
            ("画成高对比漫画，背景加网点", "bold", [("dots", 1)]),
            ("来一张柔和素描，头发画一百六十笔，背景留白", "soft", [("build", 160), ("white", 1)]),
            ("画一张层次水彩，头发画80笔，再轻一点", "wash", [("build", 80), ("pressure", 0.8)]),
            ("给我画一幅彩漫，背景换成浅蓝色", "comic", [("blue", 1)]),
            ("头发再加二十笔，别变粗，眼睛不要动", None, [("add", 20)]),
            ("把这些发丝缩细百分之三十五，位置和间距不变", None, [("width", 0.65)]),
            ("头发的排线密一点，再细一点，背景不变", None, [("add", 20), ("width", 0.8)]),
            ("头发密一点，再细一点，背景不变", None, [("fullness", 1), ("width", 0.8)]),
            ("再淡一点，笔数不变", None, [("pressure", 0.8)]),
            ("只把背景换成薄荷绿，人物不动", None, [("mint", 1)]),
            ("恢复原背景，发丝再加20笔", None, [("reset", 1), ("add", 20)]),
        ]
        for text, style, operations in cases:
            with self.subTest(text=text):
                request = compile_request(text, 2)
                self.assertEqual(request.style, style)
                self.assertEqual([(p.action, p.value) for p in request.operations], operations)
                self.assertTrue(all(p.base_revision == 2 for p in request.operations))

    def test_follow_up_in_brief(self) -> None:
        request = compile_request("现在只把刚才的线画细一点，眼睛不要动。", 3)
        self.assertTrue(request.protect_eyes)
        self.assertEqual(request.operations[0].value, 0.8)
        self.assertEqual(compile_request("头发再加两笔", 0).operations[0].value, 2)

    def test_no_silent_fallback(self) -> None:
        for text in ("水彩或者漫画", "别换成漫画", "头发加二十笔，顺便美颜",
                     "发丝再密一点，人物不动", "只改头发，背景留白", "背景留白，背景加网点",
                     "背景不变，背景换成浅蓝色", "头发加粗10%，别变粗", "眼睛不要动",
                     "画一张水彩，换成漫画", "左边刘海再细一点", "头发画三五笔",
                     "不要把头发画细20%", "把原画里的线画细20%", "头发加一百二笔", "加二 十笔",
                     "画成水彩，保持五官像素不变", "背景留白，换成漫画", "再加20笔，笔数不变"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                compile_request(text, 1)

    @unittest.skipUnless(find_spec("torch"), "需要 stroke 可选依赖")
    def test_validate_before_loading_models(self) -> None:
        from portrait_studio.paint import validate_new
        validate_new(compile_request("画一张层次水彩，头发画八十笔，再轻一点", 0))
        for text in ("画细35%", "漫画，再轻一点", "画成素描，头发画500笔", "换成水彩，恢复原背景"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                validate_new(compile_request(text, 0))


class LayerTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("cv2"), "需安装 media 可选依赖")
    def test_paper_must_connect_to_top_and_respect_locks_and_ink(self) -> None:
        c = synthetic()
        labels = np.zeros(c.hair.shape, dtype=np.uint8)
        labels[:10, :5] = 1
        bg = ~c.hair.copy()
        bg[:, :12] = False
        c.base[:] = [255, 185, 15]
        c.base[8:20, 20:27] = [245, 225, 220]
        c = replace(c, source={"medium": "comic"}, background=bg)
        mask = propose_paper(c, labels)
        self.assertTrue(mask[3, 8])  # 未选的同色背景
        self.assertFalse(mask[3, 2])  # 照片皮肤
        self.assertFalse(mask[9, 22])  # 旧背景中不同色的误选
        self.assertFalse(mask[-1, 22])  # 同色但被横贯画布的锁区隔开
        self.assertFalse(mask[c.lock | c.hair].any())
        c.base[:] = 240
        with self.assertRaisesRegex(ValueError, "黄底"):
            propose_paper(c, labels)

    def make_studio(self, medium: str) -> Studio:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        c = synthetic()
        source = {"frame_id": "mock", "region_source": "manual", "medium": medium}
        return Studio.create(Path(tmp.name)/"work", replace(c, source=source, background=~c.hair))

    def test_region_comparison_uses_the_same_base_and_excludes_locks(self) -> None:
        studio = self.make_studio("comic")
        c = studio.canvas
        photo_bg = ~c.hair
        path = studio.root.parent / "comparison.png"
        result = compare(studio, photo_bg, path)
        self.assertAlmostEqual(result["background_retained_pct"], 100*(photo_bg & ~c.lock).sum()/photo_bg.sum())
        self.assertIsNone(studio.status()["pending"])
        with Image.open(path) as image:
            base, bg, hair, both = np.split(np.asarray(image), 4, axis=1)
        np.testing.assert_array_equal(base, c.base)
        np.testing.assert_array_equal(both[c.lock], base[c.lock])
        np.testing.assert_array_equal(both[photo_bg], bg[photo_bg])
        np.testing.assert_array_equal(both[c.hair], hair[c.hair])
        with self.assertRaisesRegex(ValueError, "照片背景"):
            compare(studio, c.hair, path)

    def test_region_medians_only_use_common_subjects(self) -> None:
        rows = [
            {"style": "wash", "frame": "a", "background_retained_pct": 75, "background_mae": 10},
            {"style": "wash", "frame": "b", "background_retained_pct": 90, "background_mae": 80},
            {"style": "comic", "frame": "b", "filtered": True},
        ]
        self.assertEqual(paired_medians(rows, {"a"})["wash"]["background_mae"], 10)
        self.assertEqual(paired_medians(rows, set()), {})

    def test_multiple_edits_are_one_revision_and_independently_reversible(self) -> None:
        for medium in ("pencil", "watercolor", "comic"):
            with self.subTest(medium=medium):
                studio = self.make_studio(medium)
                base = studio.current_image()
                c = studio.canvas
                first = studio.preview_text("背景换成薄荷绿，头发画二十笔，再细一点，眼睛不要动", 0)
                self.assertEqual(len(first["operations"]), 3)
                self.assertEqual(studio.status()["current"], 0)
                self.assertEqual(studio.confirm(first["id"]), 1)
                one = studio.current_image()
                np.testing.assert_array_equal(one[c.lock], base[c.lock])
                self.assertTrue((one[c.hair] != base[c.hair]).any())
                self.assertTrue((one[~c.hair] != base[~c.hair]).any())
                if medium == "pencil":
                    self.assertTrue((one[c.hair] <= base[c.hair]).all())
                else:
                    self.assertTrue((one[c.hair] >= base[c.hair]).all())
                second = studio.preview_text("恢复原背景", 1)
                studio.confirm(second["id"])
                reopened = Studio(studio.root)
                two = reopened.current_image()
                np.testing.assert_array_equal(two[c.hair], one[c.hair])
                np.testing.assert_array_equal(two[~c.hair], base[~c.hair])
                self.assertEqual(reopened.undo(), 1)
                np.testing.assert_array_equal(reopened.current_image(), one)
                self.assertEqual(reopened.undo(), 0)
                np.testing.assert_array_equal(reopened.current_image(), base)

    def test_rejected_second_clause_preserves_preview(self) -> None:
        studio = self.make_studio("watercolor")
        preview = studio.preview_text("只把背景换成浅蓝色", 0)
        prior = [studio.index, studio.root/"preview.png", studio.root/"diff.png"]
        saved = [p.read_bytes() for p in prior]
        for text in ("背景偏暖一点，头发再加20笔", "背景留白，头发画999笔", "换成水彩，背景留白"):
            with self.assertRaises(ValueError):
                studio.preview_text(text, 0)
            self.assertEqual(saved, [p.read_bytes() for p in prior])
        studio.confirm(preview["id"])
        (studio.root/"background.png").write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "校验失败"):
            Studio(studio.root)

    def test_legacy_project_cannot_invent_background(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            studio = Studio.create(Path(tmp)/"work", synthetic())
            with self.assertRaisesRegex(ValueError, "选区"):
                studio.preview_text("背景加网点", 0)
            self.assertIsNone(studio.status()["pending"])


class PathTest(unittest.TestCase):
    def test_bridge_interpolates_parameters_and_preserves_original_segments(self) -> None:
        paper = np.full((30, 60), 240, np.uint8)
        lines = (Stroke("a", ((2.5, 10.5), (21.5, 10.5)), 1, 0.4),
                 Stroke("b", ((49.5, 10.5), (29.5, 10.5)), 3, 0.8))
        factors = (1., 0.65, 1.1)
        exact = np.array([render(paper, scale_width(lines, k)) for k in factors])
        for preserve in (True, False):
            unlinked = render_profiles(paper, lines, [], factors, preserve_overlap=preserve)
            np.testing.assert_array_equal(unlinked, exact)
            joined = render_profiles(paper, lines, [(1, 3)], factors, preserve_overlap=preserve)
            # 桥中点宽度 2、墨量 0.6；偏离中心线 1 px 时只有半高。
            self.assertEqual((joined[0, 10, 25], joined[0, 11, 25]), (96, 168))
            np.testing.assert_array_equal(joined[:, :, [6, 46]], exact[:, :, [6, 46]])
            self.assertTrue(np.all(joined[1] >= joined[0]) and np.all(joined[0] >= joined[2]))

    def test_touching_ends_can_retain_their_original_overlap(self) -> None:
        paper = np.full((16, 24), 240, np.uint8)
        lines = (Stroke("a", ((1.5, 5.5), (11.5, 5.5)), 2, 0.5),
                 Stroke("b", ((11.5, 5.5), (21.5, 5.5)), 2, 0.5))
        single, overlap = [render_profiles(paper, lines, [(1, 2)], (1.,), preserve_overlap=v)[0]
                           for v in (False, True)]
        self.assertEqual((single[5, 11], overlap[5, 11]), (120, 60))
        np.testing.assert_array_equal(overlap, render(paper, lines))

    def test_reverse_and_join_continuation_not_crossing(self) -> None:
        a = Stroke("a", ((1, 2), (5, 2)), 2, 0.7)
        b = Stroke("b", ((11, 2), (7, 2)), 2, 0.7)
        c = Stroke("c", ((5, 3), (5, 10)), 2, 0.7)
        lines = (a, b, c)
        self.assertEqual(connections(lines, tangent=False)[0], (1, 4))
        links = connections(lines, tangent=True)
        self.assertEqual(links, [(1, 3)])
        merged, untouched = join(lines, links)
        self.assertEqual(merged.points, ((1, 2), (5, 2), (7, 2), (11, 2)))
        self.assertEqual(untouched, c)
        self.assertEqual(join(lines, []), lines)

    def test_reject_cycles_and_reused_endpoints(self) -> None:
        lines = (Stroke("a", ((1, 2), (5, 2)), 2, 0.7), Stroke("b", ((8, 2), (12, 2)), 2, 0.7))
        for links in ([(1, 2), (0, 3)], [(1, 2), (1, 3)], [(1, 4)]):
            with self.assertRaises(ValueError):
                join(lines, links)
