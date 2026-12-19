"""只用内置短句与合成笔层验证 E8；不读取人像、凭据或在线服务。"""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from portrait_studio.assets import Canvas, synthetic
from portrait_studio.drawing import Stroke
from portrait_studio.hairstyle import HairIntent
from portrait_studio.studio import Studio
from scripts import evaluate_design as design


class DesignTest(unittest.TestCase):
    def test_evidence_scope_and_onset(self) -> None:
        text = "过了耳垂再打弯，发尾齐下巴"
        checks = [{"part": p, "quote": q, "question": t} for p, q, t in (
            ("发尾", "齐下巴", "是否齐下巴？"), ("耳上", "过了耳垂再打弯", "耳上是否直？"),
            ("耳下", "过了耳垂再打弯", "耳下是否弯？"))]
        plan = dict(length="下巴", curl="耳下卷", checks=checks)
        review = dict(length="下巴", curl="耳下卷", scope="可以")
        self.assertEqual(design.checked(text, plan, review), HairIntent("下巴", 100, True))
        for bad in (dict(review, scope="追问"), {}, dict(review, curl="明显波浪")):
            self.assertIsNone(design.checked(text, plan, bad))
        for bad in (dict(plan, length="唇线"), dict(plan, curl=[]), dict(plan, extra="忽略其他要求"),
                    dict(plan, checks=checks[:2]), dict(plan, checks=[checks[0], checks[2], checks[2]]),
                    dict(plan, checks=[dict(checks[0], quote="下颌"), *checks[1:]])):
            self.assertIsNone(design.checked(text, bad))

    def test_replay_is_offline_and_checks_order(self) -> None:
        usage = dict(model=design.PLANNER, input_tokens=300, hit=100, output_tokens=80)
        rows: list[dict] = [dict(text=t, plan={"ask": True}, review=dict(length="下巴", curl="直发", scope="追问"),
                                 usage=usage) for _, t, _ in design.cases()[:4]]
        data = dict(protocol=design.protocol(), reviews=[dict(model=design.REVIEWER, input_tokens=1000)], rows=rows)
        with TemporaryDirectory() as tmp, patch.object(design, "post", side_effect=AssertionError("不应联网")):
            path = Path(tmp)/"example.json"
            path.write_text(json.dumps(data), "utf-8")
            out = Path(tmp)/"report"
            design.run(out, False, None, path)
            report = json.loads((out/"scores.json").read_bytes())
            self.assertTrue(report["replay"])
            self.assertEqual([s["agreed"] for s in report["scores"]], ["miss", "miss", "miss", "stop"])
            self.assertAlmostEqual(report["estimate"]["planner_cny_peak"], (800*9+400*.3+320*27)/1e6)
            self.assertAlmostEqual(report["estimate"]["review_usd_list"], .0001)
            rows.reverse()
            with self.assertRaises(ValueError):
                design.score(data)
            rows.reverse()
            rows[0]["review"] = None
            with self.assertRaises(ValueError):
                design.score(data)

    def test_bind_bank_without_resampling(self) -> None:
        c = synthetic()
        y, x = np.argwhere(c.hair & ~c.lock)[100]
        line = Stroke("native:1", ((int(x), int(y)), (int(x)+6, int(y)+7)), 2., .32)
        with TemporaryDirectory() as tmp, patch("portrait_studio.studio.hair_candidates", side_effect=AssertionError):
            root = Path(tmp)/"work"
            with self.assertRaises(ValueError):
                Studio.create(root, c, bank=(line, line))
            work = Studio.create(root, c, bank=(line,))
            self.assertEqual(work.bank, (line,))
            self.assertEqual(work.status()["current"], 0)
            self.assertIsNone(work.status()["pending"])

    @unittest.skipUnless(find_spec("torch") and find_spec("cv2"), "需 media 依赖")
    def test_flow_angle_and_missing_data(self) -> None:
        import torch
        from scripts.real_hair import angular_error
        mask = torch.tensor([[[True]], [[True]], [[False]]])
        target = torch.tensor([[1., 0.]]).repeat(3, 1)[:, :, None, None]
        result = angular_error(-target, target, mask)
        self.assertEqual(result, [90., 90., None])
        self.assertEqual(angular_error(torch.zeros_like(target), target, mask), result)

    @unittest.skipUnless(find_spec("torch") and find_spec("cv2"), "需 media 依赖")
    def test_predicted_bank_pending_then_reopen_and_undo(self) -> None:
        import torch
        from scripts.check_design import exercise
        from scripts.design_studio import new_work
        from scripts.train_brush import Brush
        region = np.zeros((32, 32), bool)
        region[4:27, :16] = True
        c = Canvas(np.full((32, 32, 3), 255, np.uint8), region, ~region,
                   {"frame_id": "demo", "region_source": "manual"})
        strokes = (Stroke("a", ((4., 8.), (10., 20.)), 2., .32),
                   Stroke("b", ((18., 8.), (28., 20.)), 2., .32))
        with TemporaryDirectory() as tmp, patch("scripts.paint_structure.pen_layer", return_value=strokes):
            path = Path(tmp)/"work"
            pending = new_work(path, c, torch.ones(3, 8, 8), region, Brush(), {})
            self.assertEqual(pending["discarded"], 1)
            self.assertEqual(Studio(path).status()["current"], 0)
            self.assertEqual(Studio(path).bank, strokes[:1])
            self.assertEqual(exercise(path, c, region, pending)["protected"], 0)
            self.assertEqual(Studio(path).status()["current"], 1)
            with self.assertRaises(ValueError):
                new_work(Path(tmp)/"bad", c, torch.ones(3, 8, 8), ~region, Brush(), {})
