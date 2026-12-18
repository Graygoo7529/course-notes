"""不访问 05，不加载网络，检验离线编辑与版本契约。"""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from portrait_studio.__main__ import demo
from portrait_studio.assets import ADAPTER_HASH, FRAME, Canvas, synthetic, validation_frame
from portrait_studio.drawing import Stroke, hair_candidates
from portrait_studio.planning import Layer, Plan, apply
from portrait_studio.studio import Studio


class ImportTest(unittest.TestCase):
    def test_only_registered_validation_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "outputs/fs2k-extended/compare-1200"
            (directory / FRAME).mkdir(parents=True)
            split = root / "data/splits/cuhk_subject_splits.json"
            split.parent.mkdir(parents=True)
            split.write_bytes(json.dumps({"val": [{"subject_id": FRAME}]}).encode())
            digest = sha256(split.read_bytes()).hexdigest()
            run = {"split_sha256": digest, "ids": [FRAME], "filtered": [],
                   "adapters": {"fs2k-1": {"sha256": ADAPTER_HASH}}}
            (directory / "run.json").write_text(json.dumps(run), encoding="utf-8")
            frame = directory / FRAME / "fs2k-1.png"
            Image.new("RGB", (384, 480), "white").save(frame)
            with (patch("portrait_studio.assets.SPLIT_HASH", digest),
                  patch("portrait_studio.assets.FRAME_HASH", sha256(frame.read_bytes()).hexdigest())):
                self.assertEqual(validation_frame(root).source["split"], "val")
                frame.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "哈希"):
                    validation_frame(root)
                split.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "划分"):
                    validation_frame(root)


class EditingTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "work"
        self.c = synthetic()
        self.editor = Studio.create(self.root, self.c)

    def commit(self, revision: int, action: str, value: float) -> int:
        candidate = self.editor.preview(Plan(revision, action, value))
        self.assertGreater(candidate["checks"]["inside"], 0)
        self.assertEqual(candidate["checks"]["protected"], 0)
        self.assertEqual(candidate["checks"]["outside"], 0)
        return self.editor.confirm(candidate["id"])

    def test_bank_is_directional_and_reproducible(self) -> None:
        y, _ = np.indices((80, 80))
        lines = np.repeat(((y % 12)*20).astype(np.uint8)[:, :, None], 3, axis=2)
        mask = np.ones((80, 80), dtype=bool)
        strokes = hair_candidates(lines, mask, 1, limit=12)
        self.assertEqual(len(strokes), 12)
        self.assertEqual(strokes, hair_candidates(lines, mask, 1, limit=12))
        self.assertNotEqual(strokes, hair_candidates(lines, mask, 2, limit=12))
        self.assertTrue(all(np.ptp([y for x, y in s.points]) < 1e-6 for s in strokes))
        self.assertEqual(hair_candidates(np.full_like(lines, 127), mask, 1), ())

    def test_add_width_reopen_and_fork(self) -> None:
        self.commit(0, "build", 160)
        self.commit(1, "add", 20)
        v2 = self.editor.current_image()
        self.commit(2, "width", 0.65)
        with patch("portrait_studio.studio.hair_candidates", side_effect=AssertionError("不应重采样")):
            other = Studio(self.root)
            v3 = other.current_image()
            self.assertTrue(np.all(v3 >= v2) and np.any(v3 > v2))
            self.assertGreater((self.c.lock & self.c.hair).sum(), 0)
            fixed = self.c.lock | ~self.c.hair
            np.testing.assert_array_equal(v3[fixed], self.c.base[fixed])
            layers = json.loads(other.index.read_text(encoding="utf-8"))["versions"]
            _, first, dense, thin = [Layer(**v["layer"]).active(other.bank) for v in layers]
            self.assertEqual(len(first), 160)
            self.assertEqual(len(dense), 180)
            self.assertEqual(dense[:160], first)
            self.assertEqual(len({s.id for s in dense}), 180)
            for a, b in zip(dense, thin, strict=True):
                self.assertEqual((a.id, a.points, a.opacity), (b.id, b.points, b.opacity))
                self.assertAlmostEqual(b.width / a.width, 0.65, delta=1e-6)
            self.assertEqual(other.undo(), 2)
            np.testing.assert_array_equal(other.current_image(), v2)
            self.assertEqual(self.commit(2, "pressure", 0.6), 4)
            self.assertEqual(other.status()["versions"][4]["parent"], 2)
            self.assertTrue(np.any(other.current_image() > v2))
            other.checkout(3)
            np.testing.assert_array_equal(other.current_image(), v3)

    def test_preview_cancel_stale_and_retry(self) -> None:
        a = self.editor.preview(Plan(0, "build", 12))
        np.testing.assert_array_equal(self.editor.current_image(), self.c.base)
        b = self.editor.preview(Plan(0, "build", 20))
        with self.assertRaisesRegex(ValueError, "过时"):
            self.editor.confirm(a["id"])
        Studio(self.root).cancel(b["id"])
        self.assertFalse((self.root / "preview.png").exists())
        self.assertFalse((self.root / "diff.png").exists())
        with self.assertRaisesRegex(ValueError, "取消"):
            self.editor.confirm(b["id"])
        self.commit(0, "build", 10)
        c = self.editor.preview(Plan(1, "add", 20))
        self.assertEqual(Studio(self.root).confirm(c["id"]), 2)
        self.assertEqual(self.editor.confirm(c["id"]), 2)
        self.assertEqual(self.editor.status()["versions"][2]["count"], 30)
        with self.assertRaisesRegex(ValueError, "计划过时"):
            self.editor.preview(Plan(1, "add", 5))
        d = self.editor.preview(Plan(2, "pressure", 0.6))
        self.editor.undo()
        with self.assertRaisesRegex(ValueError, "过时"):
            self.editor.confirm(d["id"])
        self.editor.confirm(c["id"])
        self.assertEqual(self.editor.status()["current"], 1)

    def test_bold_demo_changes_one_control_at_a_time(self) -> None:
        result = demo(self.editor, bold=True)
        self.assertEqual(result["restored"], 4)
        self.assertTrue(result["undo_verified"])
        self.assertEqual([step["layer"] for step in result["steps"]],
                         [asdict(s) for s in (Layer(70), Layer(310), Layer(310, 1.8), Layer(310, 1.8, 0.4))])
        for step in result["steps"]:
            self.assertEqual(step["checks"]["outside"], 0)
            self.assertEqual(step["checks"]["protected"], 0)
        self.editor.checkout(1)
        light = self.editor.current_image()
        self.editor.checkout(3)
        bold = self.editor.current_image()
        self.assertGreater((light.astype(float) - bold)[self.c.hair & ~self.c.lock].mean(), 20)

    def test_capability_checks_and_invalid_edits_leave_state_alone(self) -> None:
        with self.assertRaisesRegex(ValueError, "没有可编辑"):
            self.editor.preview(Plan(0, "width", 0.65))
        self.commit(0, "build", 8)
        old = self.editor.index.read_bytes()
        for action, value, target, message in [
            ("width", 0.65, "hair", "位图"), ("reshape", 1, "hair", "局部重绘"),
            ("add", 3, "fringe.left", "点选"), ("build", 20, "hair.overlay", "已存在"),
            ("width", 1, "hair.overlay", "可见改动"), ("add", 500, "hair.overlay", "不足"),
            ("add", 1.5, "hair.overlay", "整数"), ("width", 0.01, "hair.overlay", "倍率"),
            ("pressure", float("nan"), "hair.overlay", "有限"),
        ]:
            with self.subTest(action=action, value=value), self.assertRaisesRegex(ValueError, message):
                self.editor.preview(Plan(1, action, value, target))
        self.assertEqual(old, self.editor.index.read_bytes())
        narrow = apply(Plan(1, "width", 0.65), Layer(count=8), 100)
        denser = apply(Plan(2, "add", 20), narrow, 100)
        self.assertEqual(asdict(denser), {**asdict(narrow), "count": 28})

    def test_bad_assets_and_changed_preview_are_rejected(self) -> None:
        c = self.editor.preview(Plan(0, "build", 10))
        Image.fromarray(self.c.base).save(self.root / "preview.png")
        with self.assertRaisesRegex(ValueError, "预览已变化"):
            Studio(self.root).confirm(c["id"])
        self.assertEqual(self.editor.status()["current"], 0)
        with self.assertRaises(FileExistsError):
            Studio.create(self.root, self.c)
        (self.root / "bank.json").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "校验"):
            Studio(self.root)

    def test_narrowing_matches_independent_gaussian_not_overlay(self) -> None:
        # 解析真值：水平线中段的距离只有纵坐标差；无需用同一渲染器生成答案。
        white = np.full((32, 32, 3), 250, dtype=np.uint8)
        mask = np.ones(white.shape[:2], dtype=bool)
        path = Stroke("hair:1", ((1.5, 16.5), (30.5, 16.5)), 8, 0.8)
        with patch("portrait_studio.studio.hair_candidates", return_value=(path,)):
            self.editor = Studio.create(self.root / "known", Canvas(white, mask, ~mask, {}))
        self.commit(0, "build", 1)
        self.commit(1, "width", 0.65)
        distance = np.arange(32) - 16
        expected = np.rint(250 * (1 - 0.8 * 2 ** (-4 * (distance/5.2)**2)))
        np.testing.assert_array_equal(self.editor.current_image()[:, 10, 0], expected)
