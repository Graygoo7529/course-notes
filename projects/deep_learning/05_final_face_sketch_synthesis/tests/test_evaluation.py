"""无下载、无 GPU 的感知指标、实验名单和过滤回归。"""

from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from face_sketch.evaluation.cohort import PAIRED, STOCHASTIC, paired_effects, spread_summary, style, style_gap, summarize
from face_sketch.evaluation.perceptual import fid, verify
from scripts.evaluate import sample_name, trials
from scripts.score_evaluation import load_gray, validate


class PerceptualTest(unittest.TestCase):
    def test_singular_fid(self):
        # 2048 维、仅两张不同图；同一中心平移的 FID 只等于均值差平方。
        a = np.zeros((2, 2048))
        a[1, 0] = 2
        b = a.copy()
        b[:, 1] += 3
        shifted, same = fid(a, b[::-1]), fid(a, a)
        assert shifted is not None and same is not None
        self.assertAlmostEqual(shifted, 9.)
        self.assertAlmostEqual(same, 0.)
        self.assertIsNone(fid(a[:1], b))
        # 均值相同，协方差为互相正交的两个秩一投影的两倍。
        v = a - a.mean(0)
        orthogonal = fid(v, np.roll(v, 1, axis=1))
        assert orthogonal is not None
        self.assertAlmostEqual(orthogonal, 4.)
        with self.assertRaises(ValueError):
            fid(a, b[:, :2])
        a[0] = np.nan
        with self.assertRaises(ValueError):
            fid(a, b)

    def test_fid_matches_full_covariance_reference(self):
        rng = np.random.default_rng(2026)
        a, b = rng.normal(size=(20, 5)), rng.normal(size=(25, 5))
        x, y = np.cov(a.T), np.cov(b.T)
        e, u = np.linalg.eigh(x)
        root = (u*np.sqrt(e)) @ u.T
        cross = np.sqrt(np.linalg.eigvalsh(root@y@root)).sum()
        expected = np.square(a.mean(0)-b.mean(0)).sum() + np.trace(x+y) - 2*cross
        self.assertAlmostEqual(fid(a, b), expected, places=10)

    def test_style_empty_and_direction(self):
        gray = np.full((8, 8), 235, np.uint8)
        np.testing.assert_array_equal(style(gray), [1, 0, *([0]*8)])
        self.assertEqual(style_gap(style(gray), style(gray)), 0.)
        gray[:, :3] = 79
        self.assertAlmostEqual(style(gray)[1], 3/8)
        self.assertAlmostEqual(style_gap(style(gray), style(gray.T)), 1/3)
        self.assertAlmostEqual(style_gap(style(gray), style(gray[:, ::-1])), 0.)

    def test_asset_mismatch_and_filtered_placeholder(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"img.png"
            with self.assertRaises(FileNotFoundError):
                verify(path, "missing")
            self.assertIsNone(load_gray(path, (8, 8), dict(filtered=True)))
            gray = np.zeros((8, 8), np.uint8)
            Image.fromarray(gray).save(path)
            with self.assertRaises(ValueError):
                load_gray(path, (8, 8), dict(filtered=True))
            with self.assertRaises(ValueError):
                verify(path, "bad")
            with self.assertRaises(ValueError):
                load_gray(path, (8, 8), dict(filtered=False, sha256="bad"))
            row = dict(filtered=False, sha256=sha256(gray.tobytes()).hexdigest())
            np.testing.assert_array_equal(load_gray(path, (8, 8), row), gray)


class CohortTest(unittest.TestCase):
    def test_primary_dedup_and_missing_records(self):
        seeds = [42, 1024, 2026, 3407]
        runs = list(trials(42, tuple(seeds), .6, .35, True))
        self.assertEqual(len(runs), 13)
        self.assertEqual(runs.count(("fusion", 42, .35)), 1)
        self.assertEqual(runs[-1], ("fusion_equal", 42, .6))
        self.assertEqual(sample_name("lora", 42, 42), "lora")
        self.assertEqual(sample_name("lora", 1024, 42), "lora_1024")
        with self.assertRaises(ValueError):
            list(trials(42, (42, 42), .6, .35, True))
        attempts = [dict(id="x", route=r, seed=s, strength=t, seconds=.5, filtered=False, sha256="x")
                    for r, s, t in [(k, None, None) for k in PAIRED]+runs]
        run = dict(lora="model", seed=42, seeds=seeds, n=1, attempts=attempts,
                   equal_strength_control=True, photo_strength=.6, fusion_strength=.35)
        self.assertEqual(len(validate(run, ["x"], seeds)), 16)
        with self.assertRaises(ValueError):
            validate({**run, "attempts": attempts[:-1]}, ["x"], seeds)
        attempts[-1] = attempts[0]
        with self.assertRaises(ValueError):
            validate(run, ["x"], seeds)

    def test_primary_intersection_not_union(self):
        people = ["a", "b", "c"]
        rows = []
        features = {}
        for i, person in enumerate(people):
            features[person, "artist"] = np.array([i, i+1])
            for name in ("gan", "sd"):
                if name == "sd" and person == "a":
                    continue
                features[person, name] = features[person, "artist"]+1
                rows.append(dict(id=person, route=name, mae=i, lpips=i, ssim=0., identical=i == 1,
                                 white=0., dark=0., style_gap=0., psnr=10*i))
        report = summarize(people, ("gan", "sd"), rows, features)
        self.assertEqual(report["common_ids"], ["b", "c"])
        self.assertEqual(report["available"]["gan"]["n"], 3)
        self.assertEqual(report["common"]["gan"]["mae"], 1.5)
        self.assertEqual(report["common"]["gan"]["psnr"], 20.)
        self.assertAlmostEqual(report["common"]["sd"]["fid"], 2.)
        with self.assertRaises(ValueError):
            summarize(people, ("gan", "sd"), rows+rows[:1], features)

    def test_diversity_requires_complete_seed_intersection(self):
        seeds = [42, 1024, 2026, 3407]
        rows = [dict(id="x", route=k, seeds=seeds, mae=.1, lpips=.3, style_spread=.2) for k in STOCHASTIC]
        rows.extend([dict(id="y", route="sd", seeds=seeds[:2], mae=.5, lpips=.3, style_spread=.2),
                     dict(id="z", route="sd", seeds=seeds[:1])])
        result = spread_summary(rows, ["x", "y", "z"], seeds)
        self.assertEqual(result["common_ids"], ["x"])
        self.assertAlmostEqual(result["sd"]["available"]["mae"], .3)
        self.assertAlmostEqual(result["sd"]["common"]["mae"], .1)

    def test_optional_control_does_not_define_primary_group(self):
        routes = (*PAIRED, *STOCHASTIC)
        ids = ["a", "b"]
        features = {(i, name): np.array([1., 0.]) for i in ids for name in ("artist", *routes)}
        rows = [dict(id=i, route=k, mae=.1, lpips=.2, ssim=.7, white=.6, dark=.1,
                     style_gap=.1, psnr=20., identical=False) for i in ids for k in routes]
        rows.append(dict(rows[0], route="fusion_equal", lpips=.15, ssim=.6))
        self.assertEqual(summarize(ids, routes, rows, features)["common_ids"], ids)
        control = summarize(ids, (*routes, "fusion_equal"), rows, features)
        self.assertEqual(control["common_ids"], ["a"])
        self.assertIsNone(control["common"]["fusion_equal"]["fid"])
        effects = paired_effects(rows, control["common_ids"], control=True)["fusion_equal-fusion"]
        self.assertEqual(effects["ssim"]["wins"], 0)
        self.assertEqual(effects["lpips"]["wins"], 1)
        self.assertAlmostEqual(effects["lpips"]["mean"], -.05)
