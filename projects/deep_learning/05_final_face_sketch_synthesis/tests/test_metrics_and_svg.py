"""验证 PSNR/SSIM/多样性评测算子不变量以及自适应二值线稿与三次贝塞尔 SVG 矢量化。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import torch

from face_sketch.config import VectorizeConfig
from face_sketch.evaluation import compute_multiseed_diversity, compute_psnr, compute_ssim, denormalize_to_unit
from face_sketch.postprocess import sketch_to_svg


class MetricsAndSvgTest(unittest.TestCase):
    def test_psnr_ssim_and_diversity_invariants(self) -> None:
        a = denormalize_to_unit(torch.zeros(2, 1, 64, 64))
        b = denormalize_to_unit(torch.full((2, 1, 64, 64), 0.2))
        c = denormalize_to_unit(torch.full((2, 1, 64, 64), 0.8))

        self.assertAlmostEqual(compute_ssim(a, a), 1.0, places=5)
        self.assertGreater(compute_psnr(a, b), compute_psnr(a, c))
        self.assertGreater(compute_ssim(a, b), compute_ssim(a, c))

        self.assertAlmostEqual(compute_multiseed_diversity([a, a, a]), 0.0, places=6)
        self.assertGreater(compute_multiseed_diversity([a, b, c]), 0.05)

    def test_thin_ink_survives_export_as_a_stroke(self) -> None:
        for width in (1, 2):
            sketch = np.full((128, 128), 255, np.uint8)
            sketch[60:60+width, 20:108] = 0
            result = sketch_to_svg(sketch)
            self.assertEqual(result.num_subpaths, 1)
            path = ET.fromstring(result.svg_text).find("{http://www.w3.org/2000/svg}path")
            self.assertIsNotNone(path)
            assert path is not None
            self.assertEqual(path.attrib["fill"], "none")
            self.assertIn("107,", path.attrib["d"])
            self.assertIn("20,", path.attrib["d"])

    def test_adaptive_binarization_filters_speckles_and_exports_valid_cubic_bezier_svg(self) -> None:
        # 构造白底画布：包含清晰环形素描主轮廓 + 2 像素微小孤立噪点
        sketch = np.full((128, 128), 248, dtype=np.uint8)
        yy, xx = np.ogrid[:128, :128]
        ring = np.abs(np.hypot(xx - 64.0, yy - 64.0) - 34.0) <= 2.5
        sketch[ring] = 30
        sketch[10, 10] = 40
        sketch[10, 11] = 40  # 面积仅为 2 的孤立杂点，应被 min_component_area=6 滤除

        cfg = VectorizeConfig(min_component_area=6)
        res = sketch_to_svg(sketch, cfg)

        self.assertEqual(int(res.binary_lineart[10, 10]), 255)
        self.assertEqual(int(res.binary_lineart[64, 30]), 0)
        self.assertGreaterEqual(res.num_subpaths, 2)  # 外圈与内圈孔洞构成至少两条闭合子路径
        self.assertIn(" C ", res.svg_text)

        # 验证输出为语法严格合法的 XML SVG 文档并可正常落盘
        parsed = ET.fromstring(res.svg_text)
        self.assertTrue(parsed.tag.endswith("svg"))

        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "binary.png"
            svg_path = Path(tmp) / "vector.svg"
            res.save(bin_path, svg_path)
            self.assertTrue(bin_path.is_file() and bin_path.stat().st_size > 0)
            self.assertTrue(svg_path.is_file() and svg_path.stat().st_size > 0)


if __name__ == "__main__":
    unittest.main()
