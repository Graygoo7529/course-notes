"""E7 合成回归，不依赖已下载的权重、真实人像或外部服务。"""

from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec("torch"), "需要 stroke 可选依赖")
class StructureTest(unittest.TestCase):
    def test_holdout_and_template_isolation(self) -> None:
        from scripts.plan_structure import CHALLENGE, contrasts, controls
        from scripts.structure_text import FRESH, HELD, NEGATIVE, SEEN, STUDY
        from scripts.train_structure import batches
        train = contrasts()
        self.assertNotIn(list(STUDY).index(HELD), SEEN)
        self.assertEqual(set(k for _, k in train), set(SEEN))
        extra = {s for group in (FRESH, NEGATIVE) for row in group for s in row} | set(CHALLENGE)
        self.assertTrue(extra.isdisjoint(s for s, _ in train))
        self.assertIsNone(controls("C", "A"))
        self.assertIsNone(controls("A", "D"))
        self.assertIsNone(controls("B", "E"))
        order = batches(42, 50, 10, 6)
        np.testing.assert_array_equal(order, batches(42, 50, 10, 6))
        self.assertTrue(all(np.all(np.roll(SEEN, n) != SEEN) for n in order[:, 2]))

    def test_factor_readout_cannot_use_held_examples(self) -> None:
        import torch
        from scripts.train_structure import HELD, SEEN, STUDY, factors
        x = torch.randn(3, 7, 512)
        q = torch.randn(2, 7, 512)
        first = factors({"train": x, "eval": q})
        x[:, list(STUDY).index(HELD)] += 200
        second = factors({"train": x, "eval": q})
        torch.testing.assert_close(first["eval"], second["eval"])
        torch.testing.assert_close(first["train"][:, SEEN], second["train"][:, SEEN])

    def test_saved_readout_matches_training_factors(self) -> None:
        import torch
        from scripts.train_structure import SEEN, expand_controls, factors, fit_readout, goals, readout
        rng = torch.Generator().manual_seed(42)
        x = torch.nn.functional.normalize(torch.randn(6, 7, 512, generator=rng), dim=-1)
        prompts = torch.randn(4, 512, generator=rng)
        y = torch.tensor(goals())[SEEN].repeat(len(x), 1)
        params = fit_readout(x[:, SEEN].flatten(0, 1), y)
        predicted = expand_controls(readout(params, prompts))
        self.assertEqual(predicted.shape, (4, 512))
        self.assertTrue((predicted.abs() <= 1).all())
        torch.testing.assert_close(predicted, factors({"train": x, "custom": prompts})["custom"])

    def test_text_reaches_generator_and_discriminator(self) -> None:
        import torch
        from portrait_studio.structure import StructureNet, PatchCritic, adversarial, fields, structure_loss
        model, judge = StructureNet(), PatchCritic(12, text=True)
        canvas = torch.rand(1, 9, 32, 24).expand(2, -1, -1, -1)
        text = torch.stack([torch.zeros(512), torch.ones(512)])
        raw = model(canvas, text)
        self.assertFalse(torch.allclose(raw[0], raw[1]))
        fake = fields(raw)
        self.assertEqual(fake.shape, (2, 3, 32, 24))
        truth = torch.zeros_like(fake)
        opt = torch.optim.Adam(judge.parameters())
        with self.assertRaises(ValueError):
            judge(torch.cat((canvas, truth), dim=1))
        adv, _ = adversarial(judge, opt, canvas, truth, fake, text, text.flip(0))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertGreater(float(torch.autograd.grad(adv, raw, retain_graph=True)[0].abs().sum()), 0)
        (adv+structure_loss(raw, truth)).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_missing_coverage_is_not_a_perfect_angle(self) -> None:
        import torch
        from scripts.train_structure import metrics
        truth = torch.zeros(1, 7, 3, 8, 8)
        truth[:, :, :2] = 1
        absent = metrics(torch.zeros_like(truth), truth)
        self.assertTrue(torch.isnan(absent["angle"]).all())
        self.assertTrue((absent["coverage"] == 0).all())
        pred = truth.clone()
        pred[:, :, 1] = -1
        self.assertTrue((metrics(pred, truth)["angle"] == 90).all())

    def test_draw_from_direction_then_edit_same_strokes(self) -> None:
        import torch
        from portrait_studio.stroke_data import images
        from portrait_studio.strokenet import raster
        from scripts.train_brush import Brush, teacher
        field = torch.zeros(2, 3, 64, 64)
        field[:, 0, :, :20] = 1
        field[:, 1, :, :20] = -1
        slots = teacher(field)
        self.assertEqual(int(slots[0, ..., 6].sum()), 40)
        ref = images(slots.numpy(), (1., .65))
        self.assertTrue(np.all(ref[:, 1] >= ref[:, 0]))
        np.testing.assert_allclose(raster(slots, .65).numpy()*255, ref[:, 1], atol=.51)
        brush = Brush()
        self.assertEqual(brush(torch.zeros(1, 3, 120, 96)).shape, (1, 15, 24, 7))
        rendered = raster(brush(field))
        rendered.mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in brush.parameters()))

    @unittest.skipUnless(find_spec("cv2"), "需要 media 可选依赖")
    def test_common_input_and_clipping(self) -> None:
        import torch
        from scripts.paint_structure import draw
        from scripts.prepare_structure import example
        from scripts.train_brush import Brush
        from tests.test_sidehair import example as portrait
        c, labels = portrait()
        labels[340:351, 175:205] = 11
        labels[250:312, 68:85] = 8
        labels[250:320, 299:316] = 9
        inputs, targets = example(c.base[:, :, 0], labels)
        self.assertEqual(inputs.shape, (9, 120, 96))
        self.assertEqual(targets.shape, (7, 3, 120, 96))
        self.assertTrue((targets[:, 0] <= inputs[2]+1e-6).all())
        self.assertGreater(float(np.abs(targets[0]-targets[2]).mean()), 0)
        for im in draw(c.base, torch.from_numpy(targets[0]), ~c.lock, Brush()):
            np.testing.assert_array_equal(im[c.lock], c.base[c.lock])
