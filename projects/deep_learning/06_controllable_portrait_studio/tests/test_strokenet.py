from importlib.util import find_spec
import unittest

import numpy as np

from portrait_studio.stroke_data import (
    TRAIN_EDITS, UNSEEN_EDITS, crossing_gaps, errors, images, scenes, simple_scenes, single_errors,
)


class SceneTest(unittest.TestCase):
    def test_disjoint_scenes_and_edit_targets(self) -> None:
        labels = scenes(3101, 8)
        np.testing.assert_array_equal(labels, scenes(3101, 8))
        self.assertEqual(len({row.tobytes() for row in [*labels, *scenes(3102, 8)]}), 16)
        self.assertTrue(set(TRAIN_EDITS).isdisjoint(UNSEEN_EDITS))
        targets = images(labels, (1.0, *TRAIN_EDITS))
        for before, thin, thick in targets:
            self.assertTrue(np.all(thin >= before) and np.any(thin > before))
            self.assertTrue(np.all(thick <= before) and np.any(thick < before))

    def test_response_is_signed_and_distinct_from_reconstruction(self) -> None:
        target = np.array([[[[250]], [[255]], [[50]]]], dtype=np.uint8)
        predicted = np.array([[[[240]], [[245]], [[80]]]], dtype=np.uint8)
        mae, response = errors(predicted, target)
        np.testing.assert_array_equal(mae, [[10, 10, 30]])
        np.testing.assert_array_equal(response, [[0, 40]])

    def test_omissions_are_not_zero_error(self) -> None:
        truth = simple_scenes()
        missing = np.zeros_like(truth)
        self.assertEqual(single_errors(truth, truth)["width_relative_median"], 0)
        stats = single_errors(missing, truth)
        self.assertEqual((stats["matched"], stats["singles"]), (0, 6))
        self.assertIsNone(stats["width_relative_median"])
        thin = images(truth, (0.8,))[:, 0]
        self.assertEqual(crossing_gaps(truth, thin, thin)["missing_arm"], 0)
        self.assertEqual(crossing_gaps(truth, thin, np.full_like(thin, 255))["missing_arm"], 2)


@unittest.skipUnless(find_spec("torch"), "需安装 stroke 可选依赖")
class StrokeNetTest(unittest.TestCase):
    def test_response_objective_supervises_difference_not_endpoint(self) -> None:
        import torch
        from portrait_studio.strokenet import objective, raster

        truth = torch.tensor(simple_scenes()[:1])
        prediction = truth.clone().requires_grad_()
        original = raster(truth)+0.05
        target = raster(truth, 0.65)+0.05
        base = objective(prediction, truth, original)
        endpoint = objective(prediction, truth, original, factor=0.65, edited=target)
        direct = objective(prediction, truth, original, factor=0.65, edited=target, response=True)
        # 两幅图偏差相同：差值项为零，而编辑成图项仍有损失。
        torch.testing.assert_close(direct, base)
        self.assertAlmostEqual((endpoint-base).item(), 0.5, places=5)
        with self.assertRaises(ValueError):
            objective(prediction, truth, original, response=True)

    def test_optional_probes_do_not_change_random_control(self) -> None:
        from scripts.evaluate_strokes import random_geometry

        labels = simple_scenes()
        control = random_geometry(labels, 42)
        np.testing.assert_array_equal(control[..., 6], labels[..., 6])
        np.testing.assert_array_equal(control[:6], random_geometry(labels[:6], 42))

    def test_refine_uses_only_original_and_preserves_selection(self) -> None:
        import torch
        from portrait_studio.strokenet import raster, refine

        truth = simple_scenes()[:1]
        gray = torch.tensor(images(truth, (1.0,))[:, 0])/255
        start = torch.tensor(truth)
        start[..., 5] += 1
        start[..., 6] *= 0.7
        saved = start.clone()
        result = refine(start, gray, steps=24)
        torch.testing.assert_close(saved, start)
        self.assertTrue(torch.equal(result[..., 6], saved[..., 6] >= 0.5))
        saved[..., 6] = result[..., 6]
        self.assertLess((raster(result)-gray).abs().mean(), (raster(saved)-gray).abs().mean())

    def test_raster_agrees_with_independent_paint_and_gradients(self) -> None:
        import torch
        from portrait_studio.strokenet import raster

        truth = simple_scenes()
        factors = (1.0, *TRAIN_EDITS, *UNSEEN_EDITS)
        expected = images(truth, factors)
        for j, k in enumerate(factors):
            actual = raster(torch.tensor(truth, dtype=torch.double), k)
            np.testing.assert_array_equal((actual*255).round().numpy(), expected[:, j])
        line = torch.tensor([[[26.1, 29.7, 0.8, -0.6, 11.2, 3.3, 0.8]]], dtype=torch.double,
                            requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda z: raster(z, 0.65), (line,), fast_mode=True))

    def test_assignment_and_backward(self) -> None:
        import torch
        from portrait_studio.strokenet import StrokeNet, objective, slot_loss

        torch.manual_seed(7)
        labels = simple_scenes()[-2:]
        targets = torch.tensor(images(labels, (1.0, 0.65)))/255
        truth = torch.tensor(labels)
        model = StrokeNet()
        pred = model(targets[:, 0])
        self.assertEqual(pred.shape, (2, 8, 8, 2, 7))
        torch.testing.assert_close(slot_loss(pred, truth), slot_loss(pred, truth.flip(-2)))
        altered = truth.clone()
        altered[..., :6][truth[..., 6] == 0] = 5
        torch.testing.assert_close(slot_loss(pred, truth), slot_loss(pred, altered))
        loss = objective(pred, truth, targets[:, 0], factor=0.65, edited=targets[:, 1])
        loss.backward()
        for parameter in model.parameters():
            self.assertTrue(parameter.grad is not None and torch.isfinite(parameter.grad).all())
