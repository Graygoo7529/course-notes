"""自动侧发几何、效果量与配对统计。只构造合成标签，测试不加载模型或人像。"""

from importlib.util import find_spec
import unittest

import numpy as np

from portrait_studio.assets import Canvas
from portrait_studio.finish import design, paint_finish
from portrait_studio.hairstyle import draw_guide, locate, parse_hair, propose, resolve_hair
from scripts.check_sidehair import summarize
from scripts.evaluate_sidehair import METHODS, wave_response
from scripts.export_guides import review_onset
from scripts.trace_sidehair import islands


def example() -> tuple[Canvas, np.ndarray]:
    y, x = np.indices((480, 384))
    labels = np.zeros_like(x, dtype=np.uint8)
    labels[(x > 86) & (x < 298) & (y >= 135) & (y <= 411)] = 1
    labels[230:242, 134:146] = 4
    labels[230:242, 234:246] = 5
    labels[420:] = 18
    labels[60:135, 70:310] = 13
    hair = labels == 13
    lock = (y >= 260) & (y < 265)
    base = np.full((*hair.shape, 3), 245, np.uint8)
    base[hair] = 64
    return Canvas(base, hair, lock, {"frame_id": "fixture"}), labels


class SideHairTest(unittest.TestCase):
    def test_onset_review_uses_both_sides_and_ignores_candidate_names(self) -> None:
        tips = {"a": [402., 410.], "b": [415., 416.], "c": [401., 375.]}
        result = review_onset(tips, 390, {"a": (5., 5.), "b": (0.3, 4.)})
        self.assertEqual(result["below_only"], "a")
        self.assertEqual(result["with_onset"], "b")
        self.assertNotIn("c", result["scores"])
        self.assertIsNone(review_onset(tips, 420, {})["with_onset"])
        tied = review_onset(tips, 390, {"a": (0., 3.), "b": (0., 3.)})
        self.assertIsNone(tied["with_onset"])
        self.assertIsNone(review_onset(tips, 390, {"a": (4., 3.), "b": (0., 0.)})["with_onset"])

    @unittest.skipUnless(find_spec("cv2"), "需安装 media 可选依赖")
    def test_trace_only_reports_isolated_disputed_locks(self) -> None:
        lock = np.zeros((16, 24), dtype=bool)
        lock[1:4, 4:7] = lock[6:9, 8:11] = lock[10:12, 1:3] = True
        other = np.zeros_like(lock)
        other[6, 8] = True
        blocked = np.zeros_like(lock)
        blocked[3, 6] = blocked[8, 10] = True
        before = lock.copy()
        reported = list(islands(lock, other, blocked))
        self.assertEqual([box for box, _ in reported], [[4, 1, 3, 3, 9]])
        np.testing.assert_array_equal(lock, before)

    def test_semantic_request_requires_complete_scope_and_visible_anchors(self) -> None:
        c, labels = example()
        head = locate(labels, c.hair)
        intent = parse_hair("两侧头发留到下巴，波浪强度70%，眼睛不要动")
        self.assertAlmostEqual(resolve_hair(intent, head, labels).amplitude, 0.147)
        with self.assertRaisesRegex(ValueError, "唇线"):
            resolve_hair(parse_hair("头发留到唇线，直发"), head, labels)
        with self.assertRaisesRegex(ValueError, "双耳"):
            resolve_hair(parse_hair("头发留到下巴，耳下开始明显波浪"), head, labels)
        for text in ("头发留到肩膀，直发", "头发留到下巴，波浪强度101%", "头发留到唇线，耳下开始明显波浪",
                     "头发留到下巴，直发，画掉眼睛", "头发留到下巴，耳下开始直发", "头发留到下巴，不要波浪"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_hair(text)

    @unittest.skipUnless(find_spec("cv2"), "需安装 media 可选依赖")
    def test_semantic_drafts_follow_landmarks_in_one_fixed_region(self) -> None:
        c, labels = example()
        labels[340:351, 175:205] = 11
        labels[250:312, 68:85] = 8
        labels[250:320, 299:316] = 9
        p = propose(c, labels)

        def sketch(text: str) -> np.ndarray:
            g = resolve_hair(parse_hair("头发留到"+text), p.anchors, labels)
            rgb = draw_guide(c.base, p, g)
            np.testing.assert_array_equal(rgb[~p.mask | p.lock], c.base[~p.mask | p.lock])
            return rgb

        np.testing.assert_array_equal(sketch("下巴，直发"), p.straight)
        np.testing.assert_array_equal(sketch("下巴，波浪强度100%"), p.wave)
        half = sketch("下巴，轻微波浪")
        self.assertFalse(np.array_equal(half, p.wave))
        np.testing.assert_array_equal(half, sketch("下巴，波浪强度50%"))
        late = sketch("下巴，耳下开始明显波浪")
        np.testing.assert_array_equal(late[:319], p.straight[:319])
        self.assertTrue(np.any(late[340:] != p.straight[340:]))
        shorter = sketch("唇线，直发")
        np.testing.assert_array_equal(shorter[380:], c.base[380:])
        self.assertTrue(np.any(p.straight[380:] != shorter[380:]))

    def test_reject_incomplete_labels_and_existing_length(self) -> None:
        c, labels = example()
        self.assertEqual(locate(labels, c.hair).eye_span, 100)
        for bad in (labels[:-1], labels.astype(float), labels*0):
            with self.assertRaises(ValueError):
                locate(bad, c.hair)
        labels[300:402, :76] = 13
        with self.assertRaisesRegex(ValueError, "已有"):
            propose(c, labels)

    @unittest.skipUnless(find_spec("cv2"), "需安装 media 可选依赖")
    def test_shared_permission_and_signed_wave_response(self) -> None:
        c, labels = example()
        p = propose(c, labels)
        self.assertFalse(np.any(p.mask & (c.lock | np.isin(labels, (1, 4, 5, 18)))))
        for sketch in (p.straight, p.wave):
            np.testing.assert_array_equal(sketch[~p.mask], c.base[~p.mask])
        np.testing.assert_array_equal(p.wave, propose(c, labels).wave)
        self.assertAlmostEqual(wave_response(p.straight, p.wave, p)["response"], 1)
        self.assertAlmostEqual(wave_response(p.wave, p.straight, p)["response"], -1)
        self.assertEqual(wave_response(p.wave, p.wave, p)["response"], 0)
        self.assertNotIn("response", wave_response(c.base, c.base, p))

    def test_taper_changes_only_inner_edge(self) -> None:
        c, labels = example()
        h = locate(labels, c.hair)
        recipe = design("glaze", 2, "pencil")
        plain = paint_finish(c.base, c.hair, recipe)
        faded = paint_finish(c.base, c.hair, recipe, sidehair=h)
        distance = h.side_distance(c.base.shape[1])
        np.testing.assert_array_equal(faded[:, distance < 0], c.base[:, distance < 0])
        np.testing.assert_array_equal(faded[:, distance >= .5], plain[:, distance >= .5])
        self.assertTrue(np.any(plain != faded))

    def test_filtered_and_unpaired_trials_do_not_change_person_weight(self) -> None:
        def trial(response: float) -> dict:
            return {"wave": {"response": response},
                    "methods": {m: {"dark_pct": 10, "filtered": False, "changed": 100} for m in METHODS}}

        missing = trial(100)
        missing["methods"]["straight"] = {"filtered": True}
        result = summarize([{"trials": [trial(0), missing]}, {"trials": [trial(1), trial(1)]}, {"trials": []}])
        self.assertEqual(result["response"], 0.5)
        self.assertEqual((result["people"], result["paired_people"], result["paired"]), (3, 2, 3))
        self.assertEqual((result["generated"], result["attempts"], result["rebuilt"]), (11, 12, 0))
