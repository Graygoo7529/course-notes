"""离线验证 CUHK 的文件名规则、数据清理、评测与权重使用边界。"""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from face_sketch.config import load_experiment_config
from face_sketch.data.cuhk import content_box, match_cuhk, prepare_crop
from face_sketch.experiment import generator, load_generator, scores


class CuhkTest(unittest.TestCase):
    def test_pair_keys_preserve_batch_one_and_ignore_unpaired_directories(self) -> None:
        names = ["photos/m-008-01.jpg", "photos/m1-008-01.jpg", "sketches/m1-008-01-sz1.jpg",
                 "cropped_sketch/00001.jpg", "photo/m-008-01.dat", "sketches/M2-008-01-sz1.jpg"]
        pairs = match_cuhk(reversed(names))
        self.assertEqual([(r.photo_relpath, r.sketch_relpath) for r in pairs],
                         [(names[0], names[-1]), (names[1], names[2])])
        with self.assertRaises(ValueError):
            match_cuhk(names[:-1])
        with self.assertRaises(ValueError):
            match_cuhk(names + ["sketches/m-008-01-sz1.jpg"])

    def test_registered_pair_and_isolated_border(self) -> None:
        a = np.full((250, 200), 255, np.uint8)
        a[0:8, :20] = 0
        a[10:14, 65:76] = 50
        a[40:90, 60:80] = 0
        sketch = np.array(prepare_crop(Image.fromarray(a), sketch=True, size=250))
        photo = np.array(prepare_crop(Image.fromarray(a), sketch=False, size=250))
        self.assertEqual(sketch.shape, (250, 250))
        self.assertEqual(photo.shape, (250, 250, 3))
        self.assertTrue((sketch[:18] == 255).all())
        self.assertTrue((photo[0, 25] > 245).all())
        self.assertTrue((sketch[40:90, 85:105] == 0).all())
        self.assertTrue((photo[40:90, 85:105] == 0).all())
        with self.assertRaises(ValueError):
            prepare_crop(Image.new("L", (250, 200)), sketch=True, size=250)

    def test_scores_exclude_only_padding(self) -> None:
        a = torch.zeros(2, 1, 256, 256)
        b = a.clone()
        left, _, right, _ = content_box(256)
        b[..., :left] = 1
        b[..., right:] = 1
        self.assertEqual(scores(a, b)["mae"], 0)
        b[..., left] = 1
        self.assertGreater(scores(a, b)["mae"], 0)

    def test_checkpoints_reload_norm_and_reject_wrong_split_or_route(self) -> None:
        cfg = load_experiment_config(Path(__file__).resolve().parents[1] / "configs/default.toml")
        cfg = replace(cfg, model=replace(cfg.model, base_channels=8, num_downs=2))
        net = generator(cfg, "gan", "group")
        self.assertTrue(any(isinstance(m, torch.nn.GroupNorm) for m in net.modules()))
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "best.pt"
            torch.save({"route": "gan", "size": cfg.data.image_size, "norm_type": "group",
                        "split_sha256": "one", "generator": net.state_dict()}, file)
            other = replace(cfg, model=replace(cfg.model, norm_type="instance"))
            loaded = load_generator(file, other, "one", "gan")
            x = torch.rand(1, 3, 64, 64)
            torch.testing.assert_close(loaded(x), net(x))
            with self.assertRaises(ValueError):
                load_generator(file, cfg, "other", "gan")
            with self.assertRaises(ValueError):
                load_generator(file, cfg, "one", "unet")
