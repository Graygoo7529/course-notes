"""合成小 ZIP 即可验证两种数据格式，不下载真人数据或模型。"""

from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from face_sketch.data.styles import apdrawing_pairs, fs2k_pairs, training_sketches, verified_archive


def png(image: Image.Image) -> bytes:
    data = BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


class StyleDataTest(unittest.TestCase):
    def test_style_is_not_source_and_test_is_not_training(self) -> None:
        with ZipFile(BytesIO(), "w") as archive:
            for split, key in (("train", "photo3/image0011"), ("test", "photo3/image0022")):
                archive.writestr(f"FS2K/anno_{split}.json", json.dumps([{"image_name": key, "style": 0}]))
                archive.writestr("FS2K/photo/" + key + ".JPG", b"unused")
                archive.writestr("FS2K/sketch/sketch3/sketch" + key[-4:] + ".png", png(Image.new("L", (40, 20), 50)))
            rows = fs2k_pairs(archive)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0].style, "fs2k-0")
            with patch("face_sketch.data.styles.verified_archive", return_value=archive):
                items = list(training_sketches(Path("."), "fs2k-0"))
            self.assertEqual([k for k, _ in items], ["photo3/image0011"])
            image = items[0][1]
            self.assertEqual(image.size, (384, 384))
            self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(image.getpixel((192, 192)), (50, 50, 50))

    def test_fs2k_refuses_duplicate_or_incomplete_pairs(self) -> None:
        for extra in ("duplicate", "missing", "bad_label"):
            with self.subTest(extra=extra), ZipFile(BytesIO(), "w") as archive:
                row = {"image_name": "photo1/image0011", "style": 3 if extra == "bad_label" else 1}
                archive.writestr("FS2K/anno_train.json", json.dumps([row]))
                archive.writestr("FS2K/anno_test.json", json.dumps([row] if extra == "duplicate" else []))
                archive.writestr("FS2K/photo/photo1/image0011.jpg", b"unused")
                if extra != "missing":
                    archive.writestr("FS2K/sketch/sketch1/sketch0011.jpg", b"unused")
                with self.assertRaises(ValueError):
                    fs2k_pairs(archive)

    def test_apdrawing_uses_right_half_of_originals(self) -> None:
        pair = Image.new("RGB", (1024, 512), "red")
        pair.paste("white", (512, 0, 1024, 512))
        with ZipFile(BytesIO(), "w") as archive:
            for suffix in ("", "-r1", "-r2", "-r3", "-s1", "-s2"):
                archive.writestr(f"APDrawingDB/data/train/img_1000{suffix}.png", png(pair))
            rows = apdrawing_pairs(archive)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].read(archive, target=False).getpixel((0, 0)), (255, 0, 0))
            self.assertEqual(rows[0].read(archive, target=True).getextrema(), (255, 255))
            archive.writestr("APDrawingDB/data/test/img_1000.png", png(pair))
            with self.assertRaises(ValueError):
                apdrawing_pairs(archive)

    def test_archive_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "FS2K.zip").write_bytes(b"unexpected version")
            with self.assertRaises(ValueError):
                verified_archive(Path(tmp), "fs2k")
