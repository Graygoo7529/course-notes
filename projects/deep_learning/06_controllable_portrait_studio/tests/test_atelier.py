"""画室交互编排层单元测试：自然素描/设色风格配方、预检多维灵感气泡与跨基底可逆编辑。"""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from portrait_studio.application import Workshop
from portrait_studio.assets import Canvas, synthetic
from portrait_studio.atelier import (
    Atelier,
    AtelierDesign,
    _normalize_natural_edit,
    _parse_natural_sidehair,
    preset_design,
)
from portrait_studio.studio import Studio
from portrait_studio.suggestions import _verify_edit_bubble, build_suggestions


class AtelierDesignAndSuggestionTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.workshop = Workshop(self.root)
        self.atelier = Atelier(self.workshop)

    def test_sketch_and_mood_designs_sync_preview_params(self) -> None:
        sketch = self.atelier.design("像旧书页里安静的铅笔肖像，换用古典暖米纸")
        self.assertEqual(sketch["medium"], "pencil")
        self.assertEqual(sketch["design"]["paper_tint"], "warm")
        self.assertEqual(sketch["preview_params"]["paper_rgb"], [250, 243, 230])

        autumn = self.atelier.design("一张像秋天傍晚一样安静的画，有一点怀旧，不要太鲜艳")
        self.assertEqual(autumn["medium"], "watercolor")
        self.assertEqual(autumn["design"]["chroma"], "muted")
        self.assertEqual(len(autumn["preview_params"]["primary_rgb"]), 3)

        revised = self.atelier.design("不要紫色，换成偏绿的色调", previous_id=autumn["design_id"])
        self.assertEqual(revised["medium"], "watercolor")
        self.assertIn("绿", revised["design"]["palette_name"])

    def test_create_and_edit_suggestions_balance_sketch_and_verify_executability(self) -> None:
        create_res = build_suggestions(self.atelier, mode="create", turn=0)
        self.assertEqual(len(create_res["items"]), 5)
        tags = {it["tag"] for it in create_res["items"]}
        self.assertEqual(tags, {"素描", "水彩", "漫画", "意境", "微调"})
        self.assertTrue(any(it["category"] == "sketch" for it in create_res["items"]))
        self.assertTrue(any(it["category"] == "mood" for it in create_res["items"]))

        c = synthetic()
        work_dir = self.root / ("b" * 32)
        Studio.create(work_dir, replace(c, background=~c.hair))
        state = self.atelier.inspect_work(work_dir.name)

        edit_res = build_suggestions(self.atelier, mode="edit", artwork=work_dir.name, turn=0)
        self.assertGreaterEqual(len(edit_res["items"]), 3)
        for item in edit_res["items"]:
            self.assertEqual(len(item["tag"]), 2)
            cat = _verify_edit_bubble(item.get("command") or item["text"], state, self.atelier)
            self.assertIsNotNone(cat, f"未通过可执行性预检：{item}")
        self.assertIsNone(_verify_edit_bubble("给人物戴上一顶礼帽并改变嘴角微笑", state, self.atelier))

        mock_llm_out = {
            "items": [
                {"slot": "stroke_build", "text": "在暗部发束间轻铺一层灵动排线"},
                {"slot": "glaze_watercolor", "text": "给素描发丝染上一缕清透水色"},
                {"slot": "paper_warm", "text": "铺一张温润的古典暖米素描纸"},
                {"slot": "stroke_build", "text": "让眼睛更亮一点"},
                {"slot": "stroke_build", "text": "给人物戴上墨镜并张嘴微笑"},
            ]
        }
        with patch("portrait_studio.suggestions._invoke_llm_json", return_value=mock_llm_out):
            llm_edit = build_suggestions(
                self.atelier, mode="edit", artwork=work_dir.name, adviser="openai", use_llm=True,
            )
        self.assertEqual(llm_edit["source"], "openai")
        self.assertTrue(any(it["text"] == "在暗部发束间轻铺一层灵动排线" and it["tag"] == "笔触" for it in llm_edit["items"]))
        self.assertTrue(any(it["text"] == "给素描发丝染上一缕清透水色" and it["tag"] == "罩染" for it in llm_edit["items"]))
        self.assertFalse(any("墨镜" in it["text"] for it in llm_edit["items"]))
        self.assertFalse(any("眼睛更亮" in it["text"] for it in llm_edit["items"]))

    def test_natural_sidehair_and_expanded_edit_normalization(self) -> None:
        g1 = _parse_natural_sidehair("两侧头发留到下巴，从耳下开始自然波浪")
        self.assertIsNotNone(g1)
        assert g1 is not None
        self.assertEqual((g1.length, g1.below_ears), ("下巴", True))
        self.assertGreater(g1.wave_pct, 0)

        g2 = _parse_natural_sidehair("顺着脸侧添上齐唇的轻柔微卷")
        self.assertIsNotNone(g2)
        assert g2 is not None
        self.assertEqual((g2.length, g2.wave_pct, g2.below_ears), ("唇线", 50, False))

        g3 = _parse_natural_sidehair("不要波浪，两侧留顺直发")
        self.assertIsNotNone(g3)
        assert g3 is not None
        self.assertEqual(g3.wave_pct, 0)

        self.assertIn("发丝加浓25%", _normalize_natural_edit("发丝墨色加浓 25%", 28, 200, "none", False) or "")
        self.assertIn("背景加网点", _normalize_natural_edit("给背景铺上复古漫画印刷网点", 28, 200, "none", False) or "")
        self.assertIn("头发漫画分色", _normalize_natural_edit("给发束加上赛璐珞漫画分色", 28, 200, "none", False) or "")


class AtelierEditingLifecycleTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.workshop = Workshop(self.root)
        self.atelier = Atelier(self.workshop)
        self.work_id = "c" * 32
        c = synthetic()
        canvas = replace(c, background=~c.hair & ~c.lock, source={
            **c.source, "medium": "pencil", "style": "pencil", "root_frame_id": "person-1",
        })
        Studio.create(self.root / self.work_id, canvas)
        Image.fromarray(canvas.base).save(self.root / self.work_id / "aligned.png")
        Image.fromarray(canvas.base).save(self.root / self.work_id / "draft.png")
        Image.fromarray(np.zeros(canvas.lock.shape, dtype=np.uint8)).save(self.root / self.work_id / "labels.png")

    def test_eye_edits_do_not_fall_back_to_hair_highlights(self) -> None:
        with patch("portrait_studio.atelier.configured", return_value=True), patch.object(
            self.atelier, "_llm_normalize_edit", side_effect=AssertionError("不应改写眼部指令")
        ):
            for text in ("眼睛更亮一点", "给双眼加点高光", "给眼部和头发加高光"):
                result = self.atelier.act(self.work_id, 0, text, adviser="openai")
                self.assertEqual(result["status"], "clarify")
                self.assertIn("眼部", result["message"])
                self.assertIsNone(self.atelier.inspect_work(self.work_id)["pending_id"])
        # 合成画布的暗部余量与真实照片不同；这里只核对交给渲染器的操作。
        with patch.object(self.workshop, "preview", return_value={"status": "preview"}) as preview:
            self.atelier.act(self.work_id, 0, "头发亮一点，眼睛不要动")
            self.assertIn("头发更有光泽", preview.call_args.args[2])

    def test_natural_strokes_glaze_paper_tint_and_full_undo(self) -> None:
        v0_bytes = np.asarray(self.atelier.layer_image(self.work_id, "current")).copy()
        lock = Studio(self.root / self.work_id).canvas.lock

        # 1. 自然口语建发丝排线层（无需手写“眼睛不要动”）
        p1 = self.atelier.act(self.work_id, 0, "顺着发束添一层细腻的铅笔排线")
        self.assertEqual(p1["status"], "preview")
        self.atelier.confirm_any(self.work_id, p1["candidate"]["id"])
        st1 = self.atelier.inspect_work(self.work_id)
        self.assertEqual(st1["current"], 1)
        self.assertGreater(st1["strokes"], 0)

        # 2. 自然口语无损缩细 35% + 跨媒水彩罩染
        p2 = self.atelier.act(self.work_id, 1, "把刚才这些发丝画细 35%，保持间距不变")
        self.assertEqual(p2["status"], "preview")
        self.atelier.confirm_any(self.work_id, p2["candidate"]["id"])

        p2b = self.atelier.act(self.work_id, 2, "只在素描头发上轻罩一层透明水彩")
        self.assertEqual(p2b["status"], "preview")
        self.atelier.confirm_any(self.work_id, p2b["candidate"]["id"])
        v3_bytes = np.asarray(self.atelier.layer_image(self.work_id, "current")).copy()

        # 3. 素描整纸换古典暖米纸色 + 发区向外扩展覆盖旧背景（验证背景与扩展发区自动互斥裁剪）
        studio_obj = Studio(self.root / self.work_id)
        expanded_hair = studio_obj.canvas.hair.copy()
        bg_coords = np.argwhere(studio_obj.canvas.background & ~studio_obj.canvas.lock)
        if len(bg_coords) > 0:
            expanded_hair[bg_coords[0, 0], bg_coords[0, 1]] = True
        p3 = self.atelier.act(self.work_id, 3, "换成柔和的古典暖米色素描纸")
        self.assertEqual(p3["status"], "preview")
        Image.fromarray(expanded_hair).save(self.root / self.work_id / "atelier_new_hair.png")
        cand_rgb = np.asarray(self.atelier.layer_image(self.work_id, "candidate", p3["candidate"]["id"]))
        np.testing.assert_array_equal(cand_rgb[lock], v3_bytes[lock])
        self.atelier.confirm_any(self.work_id, p3["candidate"]["id"])
        after_studio = Studio(self.root / self.work_id)
        assert after_studio.canvas.background is not None
        self.assertFalse(bool((after_studio.canvas.background & after_studio.canvas.hair).any()))
        st4 = self.atelier.inspect_work(self.work_id)
        self.assertEqual(st4["history_depth"], 1)
        self.assertTrue(st4["can_undo"])

        # 4. 跨基底快照撤销回 V3，再连续撤销回 V0，逐像素严格一致
        self.atelier.undo_any(self.work_id, st4["current"])
        np.testing.assert_array_equal(np.asarray(self.atelier.layer_image(self.work_id, "current")), v3_bytes)
        self.atelier.undo_any(self.work_id, 3)
        self.atelier.undo_any(self.work_id, 2)
        self.atelier.undo_any(self.work_id, 1)
        np.testing.assert_array_equal(np.asarray(self.atelier.layer_image(self.work_id, "current")), v0_bytes)

    def test_restyle_creates_linked_sibling_without_overwriting_original(self) -> None:
        sibling_id = "d" * 32

        def fake_generate(photo, draft, labels, source_meta, spec: AtelierDesign, out_dir: Path, *, parent_work=None):
            c = synthetic()
            Studio.create(out_dir, replace(c, source={
                **source_meta, "medium": spec.medium, "title": spec.title, "root_frame_id": "person-1",
            }))
            return {"filtered": False, "artwork": sibling_id, "title": spec.title, "medium": spec.medium}

        with patch.object(self.atelier, "_generate_with_spec", side_effect=fake_generate):
            # 将 out_dir 固定导向 sibling_id 模拟派生
            with patch("portrait_studio.atelier.uuid4") as mock_uuid:
                mock_uuid.return_value.hex = sibling_id
                res = self.atelier.act(self.work_id, 0, "换成秋天傍晚暖色调的透明水彩")
        self.assertEqual(res["status"], "restyle")
        self.assertEqual(res["medium"], "watercolor")
        info = self.atelier.inspect_work(self.work_id)
        self.assertEqual(len(info["siblings"]), 2)


if __name__ == "__main__":
    unittest.main()
