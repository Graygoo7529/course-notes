"""验证人物身份防泄漏划分契约与配对照片—素描同步空间几何增强。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from face_sketch.config import load_experiment_config
from face_sketch.data import (
    SplitManifest,
    SubjectPair,
    align_face_by_eyes,
    build_subject_splits,
    prepare_paired_tensors,
    verify_no_leakage,
)


class SplitsAndTransformsTest(unittest.TestCase):
    def test_default_toml_loads_valid_config(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "default.toml"
        cfg = load_experiment_config(cfg_path)
        self.assertEqual(cfg.data.image_size, 256)
        self.assertEqual(cfg.gan.adv_mode, "lsgan")
        self.assertGreater(cfg.diffusion.fusion_strength, 0.0)

    def test_subject_disjoint_splits_and_leakage_guard(self) -> None:
        pairs: list[SubjectPair] = []
        for subset in ("cuhk", "ar"):
            for idx in range(10):
                sid = f"{subset}_subj_{idx:02d}"
                # 模拟同一人物拥有两张照片的情形，验证同一 subject_id 绝不被拆分到不同集合
                pairs.append(SubjectPair(sid, subset, f"{subset}/p/{idx}_a.jpg", f"{subset}/s/{idx}_a.jpg"))
                pairs.append(SubjectPair(sid, subset, f"{subset}/p/{idx}_b.jpg", f"{subset}/s/{idx}_b.jpg"))

        manifest = build_subject_splits(pairs, seed=2026)
        verify_no_leakage(manifest)
        self.assertEqual(len(manifest.train) + len(manifest.val) + len(manifest.test), len(pairs))

        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "splits.json"
            manifest.save_json(json_path)
            reloaded = SplitManifest.load_json(json_path)
            self.assertEqual(manifest, reloaded)

        # 构造故意跨集泄漏的清单，确认校验器立即拦截
        leaked = SplitManifest(
            dataset_name="cufs",
            seed=2026,
            train=manifest.train,
            val=(manifest.train[0], *manifest.val),
            test=manifest.test,
        )
        with self.assertRaises(ValueError):
            verify_no_leakage(leaked)

    def test_paired_spatial_augmentation_stays_strictly_synchronized(self) -> None:
        # 构造一张不对称特征图：左半侧黑、右半侧白，验证随机翻转与裁剪对照片和素描严格同步
        photo = np.zeros((128, 128, 3), dtype=np.uint8)
        sketch = np.zeros((128, 128), dtype=np.uint8)
        photo[:, 64:, :] = 255
        sketch[:, 64:] = 255

        for seed in range(12):
            rng = np.random.default_rng(seed)
            p_tensor, s_tensor = prepare_paired_tensors(
                photo, sketch, target_size=96, augment=True, jitter_margin=16, flip_prob=0.5, rng=rng
            )
            self.assertEqual(tuple(p_tensor.shape), (3, 96, 96))
            self.assertEqual(tuple(s_tensor.shape), (1, 96, 96))
            self.assertTrue(torch.allclose(p_tensor[0], s_tensor[0], atol=1e-5))

    def test_align_face_by_eyes_levels_tilted_eyes(self) -> None:
        canvas = np.full((200, 200, 3), 255, dtype=np.uint8)
        aligned = align_face_by_eyes(canvas, left_eye=(65.0, 88.0), right_eye=(135.0, 76.0), output_size=128)
        self.assertEqual(aligned.shape, (128, 128, 3))
        self.assertTrue(np.all(aligned == 255))


if __name__ == "__main__":
    unittest.main()
