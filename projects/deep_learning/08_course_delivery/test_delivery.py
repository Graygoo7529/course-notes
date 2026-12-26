from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from audit import check_manifest, inventory, write_manifest
from build import build, export_guides, license_file
from layout import LOCAL, LICENSE, SOURCE
from paperwork import evidence_extract, manuscript


class DeliveryTests(unittest.TestCase):
    def test_draft_is_never_overwritten(self):
        with TemporaryDirectory() as tmp, patch("build.LOCAL", Path(tmp)):
            destination = Path(tmp) / "课程提交"
            destination.mkdir()
            paper = destination / "修改稿.docx"
            paper.write_bytes(b"edited")
            with self.assertRaises(FileExistsError):
                build("课程提交")
            for name in ("", ".", "..", "../07", "a/b", "a\\b"):
                with self.assertRaises(ValueError):
                    build(name)
            self.assertEqual(paper.read_bytes(), b"edited")

    def test_changed_license_is_not_copied(self):
        with TemporaryDirectory() as tmp, patch("build.LOCAL", Path(tmp)):
            source = Path(tmp) / LICENSE
            source.write_text("incomplete", encoding="utf-8")
            destination = Path(tmp) / "licenses" / LICENSE
            with self.assertRaisesRegex(ValueError, "许可"):
                license_file(destination, False)
            self.assertFalse(destination.exists())

    def test_manifest_catches_extras_and_changes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "说明.md"
            original.write_text("测试", encoding="utf-8")
            manifest = root / "SHA256SUMS"
            write_manifest(manifest, inventory(root))
            backup = manifest.read_bytes()
            (root / ".env").touch()
            original.write_text("改动", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"\.env.*说明.md"):
                check_manifest(root)
            self.assertEqual(manifest.read_bytes(), backup)

    def test_export_preserves_guide_introductions_and_license_links(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            export_guides(root)
            for name, dest in (("数据与预处理.md", "data/README.md"), ("权重与许可.md", "WEIGHTS.md")):
                original = (SOURCE / "guides" / name).read_text("utf-8")
                exported = (root / dest).read_text("utf-8")
                intro, body = original.split("\n## ", 1)
                self.assertTrue(exported.startswith(intro))
                self.assertTrue(exported.endswith("\n## " + body))
                self.assertIn("licenses/使用说明.md", exported)
            self.assertIn("licenses/" + LICENSE, (root / "WEIGHTS.md").read_text("utf-8"))

    def test_report_uses_current_appendices_and_only_table_extract(self):
        original = (SOURCE / "report/报告.md").read_text("utf-8")
        text = manuscript()
        self.assertEqual(original.split("## 附录 B")[1], text.split("## 附录 B")[1])
        self.assertNotIn("待填写", text)
        self.assertNotIn("demo/", text)
        extract = evidence_extract(text)
        self.assertNotIn("![", extract)
        self.assertNotIn("附录 B", extract)
        for n in range(5, 20):
            marker = f"**表 {n}　"
            self.assertEqual(original.split(marker)[1].split("\n\n")[1],
                             extract.split(marker)[1].split("\n\n")[1])
        with self.assertRaises(ValueError):
            evidence_extract(text.replace("**表 9　", "**表 99　"))

    @unittest.skipUnless((LOCAL / "课程提交_定稿").exists(), "没有本机定稿")
    def test_actual_bundle(self):
        from audit import audit
        audit(LOCAL / "课程提交_定稿")


if __name__ == "__main__":
    unittest.main()
