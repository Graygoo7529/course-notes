"""不访问课程数据或模型文件，检验 M3、M4 和 M5 交接约束。"""

from dataclasses import asdict, replace
from importlib.util import find_spec
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from portrait_studio.assets import synthetic
from portrait_studio.commands import compile_edit
from portrait_studio.planning import Plan
from portrait_studio.studio import Studio
from scripts.check_portraits import hair_patch, paired_effects, replay


class CommandsTest(unittest.TestCase):
    def test_units_keep_and_context(self) -> None:
        for text, action, value in [
            ("头发再加２０笔，别变粗", "add", 20), ("再密一点", "add", 20),
            ("把这些发丝画细 35%，位置和间距别变，眼睛锁住。", "width", 0.65),
            ("发丝加粗15%，笔数不变", "width", 1.15), ("再轻一些", "pressure", 0.8),
            ("画淡40%，线宽不变", "pressure", 0.6),
        ]:
            with self.subTest(text=text):
                self.assertEqual(compile_edit(text, 2, eyes_protected=True), Plan(2, action, value))

    def test_reject_instead_of_partial_edit(self) -> None:
        for text in ("头发不要加20笔", "头发加20笔，笔数不变", "画细35%，线宽不变",
                     "加粗10%，别变粗", "只改左边刘海最后三根", "卷发再画细35%",
                     "头发再加20笔，脸颊留白", "头发加2 0笔", "画细100%", "画细-30%",
                     "加20笔，再细一点", "原有发丝画细35%", "画细35%，眼睛锁住", "换成彩漫"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                compile_edit(text, 0, eyes_protected=False)

    def test_pending_preserved_on_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            studio = Studio.create(Path(tmp)/"work", synthetic())
            with self.assertRaisesRegex(ValueError, "没有可编辑"):
                studio.preview_text("再轻一点", 0)
            candidate = studio.preview_text("发区画20笔", 0)
            with self.assertRaises(ValueError):
                studio.preview_text("发梢再细一点", 0)
            self.assertEqual(studio.status()["current"], 0)
            studio.confirm(candidate["id"])
            with self.assertRaisesRegex(ValueError, "过时"):
                studio.preview_text("再轻一点", 0)
            self.assertEqual(studio.status()["current"], 1)

    def test_replay_does_not_modify_original(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            c = replace(synthetic(), source={"frame_id": "mock", "region_source": "manual"})
            original = Studio.create(Path(tmp)/"original", c)
            result = replay(original, Path(tmp)/"copy")
            self.assertEqual(original.status()["current"], 0)
            self.assertEqual(len(result["checks"]), 4)
            self.assertTrue(result["undo_verified"])

    def test_patch_uses_lock_and_fixed_tiebreak(self) -> None:
        canvas = synthetic()
        canvas.hair[:] = True
        canvas.lock[:] = False
        canvas.lock[:, :20] = True
        obj = Mock(canvas=canvas)
        record, patch = hair_patch(obj)
        self.assertEqual(record, {"x": 20, "y": 0, "accepted": True, "coverage": 1.0})
        self.assertEqual(patch.shape, (64, 64))
        canvas.lock[:, 60:] = True
        self.assertFalse(hair_patch(obj)[0]["accepted"])


@unittest.skipUnless(find_spec("torch"), "需安装 stroke 可选依赖")
class ModelsTest(unittest.TestCase):
    def test_content_crop_and_scores(self) -> None:
        import torch
        from portrait_studio.validation import portrait, scores
        x = torch.zeros(1, 1, 256, 256)
        y = x.clone()
        y[..., :26] = -1
        y[..., -26:] = 1
        self.assertEqual(scores(x, y)["mae"], 0)
        self.assertAlmostEqual(scores(x, y)["ssim"], 1, places=5)
        np.testing.assert_array_equal(np.array(portrait(y)), np.full((480, 384, 3), 127))
        y[..., 26] = -1
        self.assertGreater(scores(x, y)["mae"], 0)

    def test_weight_and_split_validation_before_loading(self) -> None:
        from portrait_studio.validation import load_generator, local, validation_pairs
        from portrait_studio.parsing import load_parser
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"assets"
            for file in ("outputs/pilot/gan-gn/best.pt", "data/splits/cuhk_subject_splits.json", "model.pth"):
                path = root/file
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_bytes(b"changed")
            for fn in (lambda: load_generator(root, "gan", "cpu"), lambda: validation_pairs(root),
                       lambda: load_parser(root/"model.pth", "cpu"), lambda: local(root, "..")):
                with self.assertRaises(ValueError):
                    fn()

    def test_hair_intersection_and_protection(self) -> None:
        from portrait_studio.parsing import HAIR, regions
        photo = np.zeros((80, 80), dtype=np.uint8)
        photo[:40] = HAIR
        photo[46, 30], photo[46, 50] = 4, 5
        draft = photo.copy()
        draft[35, 20] = 6
        hair, lock, record = regions(photo, draft)
        self.assertTrue(record["ready"])
        self.assertTrue(lock[31, 20] and lock[46, 50])
        self.assertFalse((hair & ((photo != HAIR) | (draft != HAIR))).any())
        self.assertFalse(regions(photo, np.zeros_like(photo))[2]["ready"])
        photo[46, 30] = 0
        self.assertFalse(regions(photo, draft)[2]["ready"])
        with self.assertRaises(ValueError):
            regions(photo, draft.astype(float))

    def test_recipe_matrix_and_missing_pairs(self) -> None:
        from portrait_studio.media import recipes
        plan = recipes(True)
        self.assertEqual(plan["return-pencil"], plan["fs2k-1"])
        self.assertEqual(len(set(plan.values())), 19)
        people = []
        for i in range(2):
            renders = {k: {"filtered": False, "foreground_span": 0 if r.adapter is None else 10+2*i}
                       for k, r in plan.items()}
            if i:
                for k in ("gan-neutral-comic", "gan-comic-comic", "comic-neutral-comic"):
                    renders[k] = {"filtered": True}
            people.append({"renders": renders})
        cfg = {"subjects": people, "diffusion": {"recipes": {k: asdict(r) for k, r in plan.items()}}}
        effects = paired_effects(cfg, "comic")
        self.assertEqual(effects["accepted"], 13)
        self.assertEqual(effects["adapter"], {"pairs": 5, "people": 2, "delta_foreground_span": 11})

    def test_reset_adapter_after_filter_failure_and_success(self) -> None:
        from portrait_studio.media import generate, recipes
        photo = Image.new("RGB", (384, 480))
        pipe = Mock(device="cpu")
        plan = recipes(False)
        pipe.side_effect = [SimpleNamespace(nsfw_content_detected=[True]), RuntimeError("failed"),
                            SimpleNamespace(nsfw_content_detected=[False], images=[photo]),
                            SimpleNamespace(nsfw_content_detected=None)]
        self.assertIsNone(generate(pipe, photo, plan["comic"]))
        self.assertEqual(pipe.disable_lora.call_count, 1)
        with self.assertRaises(RuntimeError):
            generate(pipe, photo, plan["watercolor"])
        self.assertEqual(pipe.disable_lora.call_count, 2)
        self.assertIs(generate(pipe, photo, plan["return-pencil"]), photo)
        self.assertEqual(pipe.disable_lora.call_count, 3)
        with self.assertRaises(ValueError):
            generate(pipe, photo, plan["SD-pencil"])
        self.assertEqual(pipe.disable_lora.call_count, 5)
        self.assertEqual([c.kwargs["generator"].initial_seed() for c in pipe.call_args_list], [42]*4)
