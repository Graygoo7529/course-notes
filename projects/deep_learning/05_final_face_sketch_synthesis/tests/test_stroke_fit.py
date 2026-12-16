"""可微渲染的最小契约。无需人脸、权重或 GPU。"""

import unittest

import torch

from scripts.fit_strokes import render


class StrokeFitTest(unittest.TestCase):
    def test_width_is_full_width_at_half_maximum(self) -> None:
        line = torch.tensor([[1.5, 3.5, 6.5, 3.5, 2.0, 0.8]])
        ink = 1 - render(line, 7, 8)
        self.assertAlmostEqual(ink[3, 4].item(), 0.8)
        self.assertAlmostEqual(ink[2, 4].item(), 0.4)
        self.assertAlmostEqual(ink[4, 4].item(), 0.4)
        self.assertAlmostEqual(ink[3, 0].item(), 0.4)  # 有限线段的圆端
        self.assertAlmostEqual((1 - render(line.repeat(2, 1), 7, 8))[3, 4].item(), 0.96)

    def test_can_change_width_without_moving_endpoints(self) -> None:
        original = torch.tensor([[1.5, 3.5, 6.5, 3.5, 2.0, 0.8]])
        thin = original.clone()
        thin[:, 4] *= 0.6
        before, after = render(original, 7, 8), render(thin, 7, 8)
        torch.testing.assert_close(before[3, 1:7], after[3, 1:7])
        self.assertGreater(after[2, 4].item(), before[2, 4].item())

    def test_gradients_reach_geometry_and_brush(self) -> None:
        strokes = torch.tensor([[3.4, 1.7, 8.2, 7.6, 1.7, 0.74], [1.3, 6.7, 9.1, 5.2, 2.2, 0.52]],
                               dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda s: render(s, 10, 12), (strokes,)))
        grad, = torch.autograd.grad(render(strokes, 10, 12).mean(), strokes)
        self.assertTrue(torch.isfinite(grad).all() and (grad.abs() > 1e-6).all())
