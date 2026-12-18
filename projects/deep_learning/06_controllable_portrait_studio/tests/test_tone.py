from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest

import numpy as np

from portrait_studio.stroke_data import PAPER, simple_scenes, strokes
from portrait_studio.tone_data import FACTORS, measurements, repaint, samples


class ToneDataTest(unittest.TestCase):
    def test_scene_prefix_and_signed_changes(self) -> None:
        paper, target = samples(4101, 1)
        more, frames = samples(4101, 2)
        np.testing.assert_array_equal(paper, more[:4])
        np.testing.assert_array_equal(target, frames[:4])
        self.assertTrue((target <= paper[:, None]).all())
        self.assertTrue((target[:, 1] >= target[:, 0]).all())
        self.assertTrue((target[:, 3] <= target[:, 0]).all())
        self.assertTrue(all(not v.any() for v in measurements(target, target, paper, paper).values()))
        copy = np.broadcast_to(target[:, :1], target.shape)
        scores = measurements(copy, target, target[:, 0], paper)
        self.assertFalse(scores["recon"].any())
        for key in ("response", "drift65", "base_mae", "base_grad"):
            self.assertTrue((scores[key] > 0).all())

    def test_opacity_follows_slot_not_selection_order(self) -> None:
        scene = simple_scenes()[-1]
        alpha = np.zeros(scene.shape[:-1])
        alpha[scene[..., 6] == 1] = (0.2, 0.7)
        layer = strokes(scene, alpha)
        self.assertEqual([s.opacity for s in layer], [0.2, 0.7])
        self.assertEqual([s.id for s in layer], [s.id for s in strokes(scene)])
        with self.assertRaises(ValueError):
            strokes(scene, np.array([0.2, 0.7]))


@unittest.skipUnless(find_spec("torch"), "需安装 stroke 可选依赖")
class ToneFitTest(unittest.TestCase):
    def test_only_oracle_receives_true_paper(self) -> None:
        import torch
        from portrait_studio.strokenet import StrokeNet
        from scripts.evaluate_tone import compare

        torch.manual_seed(11)
        model = StrokeNet().eval()
        paper, target = samples(4101, 1)
        with tempfile.TemporaryDirectory() as tmp:
            val = Path(tmp) / "val"
            probe = Path(tmp) / "probe"
            reference = compare(model, target[:, 0], val, "cpu", 2, synthetic=(paper, target))
            blind = compare(model, target[:, 0], probe, "cpu", 2)
            self.assertEqual(set(reference) - set(blind), {"oracle"})
            for name in blind:
                with np.load(val / f"{name}.npz") as a, np.load(probe / f"{name}.npz") as b:
                    for key in ("slots", "base", "opacity"):
                        np.testing.assert_array_equal(a[key], b[key])
            with np.load(val / "oracle.npz") as oracle:
                np.testing.assert_array_equal(oracle["base"], paper)

    def test_layer_raster_matches_saved_representation(self) -> None:
        import torch
        from portrait_studio.strokenet import raster

        slots = simple_scenes()[-2:]
        alpha = np.random.default_rng(42).uniform(0.12, 0.93, slots.shape[:-1])
        base = np.stack([PAPER-60, PAPER-120])
        frames = repaint(slots, base, alpha)
        for i, factor in enumerate(FACTORS):
            transmittance = raster(torch.tensor(slots).double(), factor, opacity=torch.tensor(alpha))
            np.testing.assert_array_equal(np.rint(transmittance.numpy()*base), frames[:, i])

    def test_tone_cannot_copy_pixels_or_mutate_input(self) -> None:
        import torch
        from portrait_studio.strokenet import fit_layer, normalize_ink, tone_controls

        start = torch.tensor(simple_scenes()[:1])
        gray = torch.full((1, 64, 64), 0.6)
        gray[:, 12:14] = 0.1
        controls = tone_controls(gray)
        self.assertEqual(controls.shape, (1, 4, 4))
        self.assertTrue((controls == 0.6).all())
        with self.assertRaises(ValueError):
            fit_layer(start, gray, 1, base=gray, learn_base=True)
        with self.assertRaises(ValueError):
            fit_layer(start, gray, 1, ink="budget")
        blank = torch.zeros_like(gray)
        self.assertTrue(torch.isfinite(normalize_ink(blank, tone_controls(blank))).all())
        saved = start.clone(), controls.clone()
        slots, base, opacity = fit_layer(start, gray, 5, base=controls, learn_base=True, ink="learn")
        torch.testing.assert_close(start, saved[0])
        torch.testing.assert_close(controls, saved[1])
        torch.testing.assert_close(slots[..., 6], start[..., 6])
        self.assertTrue(((opacity >= 0.05) & (opacity <= 0.95)).all())
        self.assertTrue(((base >= 0) & (base <= 1)).all())

    def test_soft_start_delays_selection_until_after_fit(self) -> None:
        import torch
        from portrait_studio.strokenet import fit_layer, raster

        start = torch.tensor(simple_scenes()[:1])
        gray = raster(start)
        start[..., 6] *= 0.2
        frozen, _, _ = fit_layer(start, gray, 2, ink="learn")
        soft, _, alpha = fit_layer(start, gray, 2, ink="soft")
        self.assertFalse(frozen[..., 6].any())
        self.assertTrue(soft[..., 6].any())
        self.assertTrue(torch.equal(soft[..., 6].bool(), alpha >= 0.05))

    def test_budget_is_per_image_including_empty(self) -> None:
        import torch
        from portrait_studio.strokenet import fit_layer, raster

        start = torch.tensor(simple_scenes()[-3:])
        gray = raster(start)
        start[1, ..., 6] *= 0.3
        layer, _, _ = fit_layer(start, gray, 4, ink="budget")
        self.assertEqual(layer[..., 6].sum((1, 2, 3)).tolist(), [1, 0, 2])
