from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import prepare
from scripts.verify import verify_files


class SubmissionTests(unittest.TestCase):
    def test_code_only_works_without_assets(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("guides/05.md", "guides/06.md", "guides/交付说明.md", "guides/权重与许可.md",
                         "guides/数据与预处理.md", "scripts/verify.py", "weights.sha256"):
                prepare.copy(prepare.ROOT / name, root / name)
            with patch.object(prepare, "ROOT", root):
                out = prepare.prepare("copy", weights=False, portraits=False)
                with self.assertRaises(FileExistsError):
                    prepare.prepare("copy", weights=False, portraits=False)
                with self.assertRaises(ValueError):
                    prepare.prepare("../other", weights=False, portraits=False)
            verify_files(out, out / "SHA256SUMS")
            self.assertEqual(len(prepare.check_split(out / "code/05")), 19)
            for key in ("05", "06"):
                code = out / "code" / key
                self.assertIn("torch==2.10.0+cu128", (code / "requirements.txt").read_text("utf-8"))
                self.assertTrue((code / "uv.lock").is_file())
            self.assertTrue((out / "code/05/scripts/prepare_dataset.py").is_file())
            self.assertTrue((out / "code/06/scripts/check_paper_prior.py").is_file())
            for path in out.rglob("*"):
                self.assertNotIn(path.name, {".env", ".venv", "outputs", "web", "weights", "evidence", "demo"})
                self.assertNotIn(path.suffix, {".pt", ".safetensors", ".png", ".jpg", ".zip"})
            manifest = out / "code/05/data/splits/cuhk_subject_splits.csv"
            manifest.write_text("missing\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "划分"):
                prepare.check_split(out / "code/05")
            with self.assertRaisesRegex(ValueError, "摘要不一致"):
                verify_files(out, out / "SHA256SUMS")

    def test_report_structure(self):
        paper = (prepare.ROOT / "report/报告.md").read_text("utf-8")
        main, refs = paper.split("## 参考文献")
        refs = refs.split("## 附录")[0]
        self.assertEqual(set(re.findall(r"\[(\d+)\]", main)), set(re.findall(r"^\[(\d+)\]", refs, re.M)))
        for kind in ("图", "表"):
            labels = re.findall(rf"^\*\*{kind} (\d+)　", main, re.M)
            self.assertEqual(labels, [str(n) for n in range(1, 10)])
        self.assertEqual(len(set(re.findall(r"!\[.*?\]\((figures/.*?\.png)\)", main))), 9)
        prose = "".join(line for line in main.split("## 1 引言")[1].splitlines()
                        if not line.startswith(("#", "|", "!", "**", ">")))
        self.assertGreaterEqual(len(re.findall("[一-鿿]", prose)), 5000)

    def test_weight_registry(self):
        entries = (prepare.ROOT / "weights.sha256").read_text("ascii").splitlines()
        self.assertEqual(len({entry.split()[1] for entry in entries}), 17)
        for entry in entries:
            self.assertRegex(entry, r"^[a-f0-9]{64}  0[56]/outputs/[\w/-]+\.(pt|safetensors)$")
