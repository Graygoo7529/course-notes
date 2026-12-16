"""跨媒介训练保留 RGB；不需要加载任何扩散权重。"""

import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from face_sketch.data.styles import STYLE_PROMPT
from face_sketch.diffusion import PORTRAIT_SIZE, REVISION
from face_sketch.media import NEUTRAL_PROMPT, image_digest, initial_key, references, render_plan, studio_initial


class MediaTest(unittest.TestCase):
    def test_references_keep_color_and_reject_wrong_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "7811.png"
            Image.new("RGB", PORTRAIT_SIZE, "red").save(path)
            record = {"revision": REVISION, "style": "watercolor", "source": "sd15-text-to-image",
                      "size": list(PORTRAIT_SIZE), "images": [
                          {"seed": 7810}, {"seed": 7811, "sha256": image_digest(path)},
                          {"seed": 7815, "filtered": True},
                      ]}
            (folder / "manifest.json").write_text(json.dumps(record), encoding="utf-8")
            (key, image), = references(folder, "watercolor")
            self.assertEqual(key, "7811")
            self.assertEqual(image.getpixel((1, 1)), (255, 0, 0))
            with self.assertRaisesRegex(ValueError, "媒介"):
                list(references(folder, "comic"))
            Image.new("RGB", PORTRAIT_SIZE, "blue").save(path)
            with self.assertRaisesRegex(ValueError, "校验"):
                list(references(folder, "watercolor"))

    def test_old_black_and_white_comparison_is_unchanged(self) -> None:
        styles = ["cuhk", "fs2k-0", "apdrawing"]
        plan = render_plan(styles, "fixed")
        self.assertEqual([item.label for item in plan], ["SD", *styles])
        self.assertEqual({item.prompt for item in plan}, {STYLE_PROMPT})
        with self.assertRaisesRegex(ValueError, "黑白"):
            render_plan(["comic"], "fixed")

    def test_medium_pairs_change_only_the_active_adapter(self) -> None:
        styles = ["fs2k-1", "watercolor", "comic"]
        neutral = render_plan(styles, "neutral")
        self.assertEqual([item.adapter for item in neutral], [None, *styles])
        self.assertEqual({item.prompt for item in neutral}, {NEUTRAL_PROMPT})
        plan = render_plan(styles, "media")
        self.assertEqual(len({item.prompt for item in plan}), 3)
        for i, name in enumerate(styles):
            off, on = plan[2 * i:2 * i + 2]
            self.assertIsNone(off.adapter)
            self.assertEqual(on.adapter, name)
            self.assertEqual(on.prompt, off.prompt)

    def test_studio_reuses_the_right_initial_even_for_interleaved_styles(self) -> None:
        plan = render_plan(["fs2k-1", "comic", "fs2k-2", "watercolor"], "studio")
        self.assertEqual([initial_key(item) for item in plan],
                         ["cGAN", "cGAN", "Initial-comic", "Initial-comic", "cGAN",
                          "Initial-watercolor", "Initial-watercolor"])
        photo = Image.new("RGB", PORTRAIT_SIZE, (99, 210, 245))
        draft = Image.new("RGB", PORTRAIT_SIZE, "white")
        self.assertIs(studio_initial(photo, draft, "pencil", 42), draft)
        comic = studio_initial(photo, draft, "comic", 42)
        watercolor = studio_initial(photo, draft, "watercolor", 42)
        self.assertEqual(comic.getpixel((0, 0)), (255, 175, 23))
        self.assertNotEqual(watercolor, comic)
        self.assertEqual(watercolor, studio_initial(photo, draft, "watercolor", 42))
        self.assertNotEqual(watercolor, studio_initial(photo, draft, "watercolor", 1024))
