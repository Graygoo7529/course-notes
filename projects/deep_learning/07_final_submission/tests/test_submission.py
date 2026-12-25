import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import prepare
from scripts.figures import selected_ids
from scripts.verify import check_evidence, check_glaze, check_language, verify_files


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
            split = prepare.check_split(out / "code/05")
            self.assertEqual([len(split[k]) for k in ("train", "val", "test")], [131, 19, 38])
            for key in ("05", "06"):
                code = out / "code" / key
                self.assertIn("torch==2.10.0+cu128", (code / "requirements.txt").read_text("utf-8"))
                self.assertTrue((code / "uv.lock").is_file())
            self.assertTrue((out / "code/05/scripts/prepare_dataset.py").is_file())
            self.assertTrue((out / "code/06/scripts/check_paper_prior.py").is_file())
            self.assertTrue((out / "code/06/scripts/check_glaze.py").is_file())
            self.assertTrue((out / "code/06/tests/test_api.py").is_file())
            self.assertEqual({p.name for p in (out / "code/06/web").iterdir()},
                             {"index.html", "studio.css", "studio.js", "api.js", "camera.js", "renderer.js"})
            for path in out.rglob("*"):
                self.assertNotIn(path.name, {".env", ".venv", "outputs", "weights", "evidence", "demo"})
                self.assertNotIn(path.suffix, {".pt", ".safetensors", ".png", ".jpg", ".mp4", ".zip"})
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
        for kind, count in (("图", 23), ("表", 19)):
            labels = re.findall(rf"^\*\*{kind} (\d+)　", main, re.M)
            self.assertEqual(labels, [str(n) for n in range(1, count + 1)])
        figures = re.findall(r"!\[.*?\]\(figures/(\d+)-.*?\.png\)", main)
        self.assertEqual(figures, [f"{i:02d}" for i in range(1, 24)])
        appendix = paper.split("## 附录 C　")[1]
        self.assertIn("**图 C1　", appendix)
        self.assertEqual(re.findall(r"!\[.*?\]\(figures/(.*?)\)", appendix), ["C1-studio.png"])
        self.assertNotIn("镜框", main.split("## 2 相关工作")[0])
        prose = "".join(line for line in main.split("## 1 引言")[1].splitlines()
                        if not line.startswith(("#", "|", "!", "**", ">")))
        self.assertGreaterEqual(len(re.findall("[一-鿿]", prose)), 5000)

    def test_filtered_examples_are_not_skipped(self):
        ids = list("abcdefg")
        self.assertEqual(selected_ids(ids, ids), list("abcde"))
        self.assertEqual(selected_ids(ids, list("acdefg")), list("abcdef"))
        with self.assertRaises(ValueError):
            selected_ids(ids, ids[:4])

    @unittest.skipUnless((prepare.PROJECTS["05"] / "outputs/test-38/scored/summary.json").exists()
                         and (prepare.PROJECTS["06"] / "outputs/experiments/28-paper-prior.json").exists()
                         and (prepare.PROJECTS["06"] / "outputs/experiments/glaze-29/checks.json").exists(),
                         "需要已有的两组本机实验记录，不在测试中生成新图")
    def test_frozen_evidence(self):
        ids = prepare.check_split(prepare.PROJECTS["05"])
        with TemporaryDirectory() as folder:
            out = Path(folder)
            for name in ("uv.lock", "configs/default.toml", "data/splits/cuhk_subject_splits.json"):
                prepare.copy(prepare.PROJECTS["05"] / name, out / "code/05" / name)
            prepare.copy(prepare.ROOT / "weights.sha256", out / "weights.sha256")
            prepare.export_evidence(out)
            prepare.copy(prepare.ROOT / "report/报告.md", out / "report/报告.md")
            check_evidence(out, ids["val"], ids["test"])
            paper = out / "report/报告.md"
            original = paper.read_text("utf-8")
            paper.write_text(original.replace("−1.16 |", "+1.16 |"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "表 14"):
                check_evidence(out, ids["val"], ids["test"])
            paper.write_text(original.replace("17.8%", "97.8%"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "表 12"):
                check_evidence(out, ids["val"], ids["test"])
            paper.write_text(original, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "测试名单"):
                check_evidence(out, ids["val"], ids["test"][::-1])
            with (out / "evidence/test-38/scored/cases.csv").open("ab") as stream:
                stream.write(b"\n")
            with self.assertRaisesRegex(ValueError, "摘要不一致"):
                check_evidence(out, ids["val"], ids["test"])

    @unittest.skipUnless((prepare.PROJECTS["06"] / "outputs/experiments/glaze-29/checks.json").exists(),
                         "需要本机罩染记录")
    def test_glaze_rejects_rollback_and_missing_filtered_case(self):
        paper = (prepare.ROOT / "report/报告.md").read_text("utf-8")
        val = prepare.check_split(prepare.PROJECTS["05"])["val"]
        source = prepare.PROJECTS["06"] / "outputs"
        with TemporaryDirectory() as folder:
            root = Path(folder)
            exps = root / "experiments"
            path = exps / "glaze-29/checks.json"
            prepare.copy(source / "experiments/glaze-29/checks.json", path)
            prepare.copy(source / "compose-val/report.json", root / "compose-val/report.json")
            check_glaze(exps, val, paper)
            with self.assertRaisesRegex(ValueError, "图 23"):
                check_glaze(exps, val, paper.replace("17.44", "17.45"))
            data = json.loads(path.read_bytes())
            data["edges"] = [r for r in data["edges"] if not r["filtered"]]
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "图 23"):
                check_glaze(exps, val, paper)
            row = data["widths"][0]
            row["clear"]["pixels"] = row["original"]
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "图 18"):
                check_glaze(exps, val, paper)

    @unittest.skipUnless((prepare.PROJECTS["06"] / "outputs/experiments/25-art/report.json").exists(),
                         "需要本机开发题和绘画存档")
    def test_language_examples_match_proposals(self):
        with TemporaryDirectory() as folder:
            exps = Path(folder)
            prepare.export_language(prepare.PROJECTS["06"] / "outputs/experiments", exps)
            path = exps / "25-language.json"
            data = json.loads(path.read_bytes())
            self.assertEqual(set(data), {"adviser", "decision", "plans", "audit", "examples"})
            self.assertFalse(any("reason" in row or "answer" in row for row in data["plans"]))
            data["audit"].reverse()
            path.write_text(json.dumps(data), encoding="utf-8")
            check_language(exps)
            data["examples"][0]["command"] = "替换画法"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "图 12"):
                check_language(exps)

    def test_weight_registry(self):
        entries = (prepare.ROOT / "weights.sha256").read_text("ascii").splitlines()
        self.assertEqual(len({entry.split()[1] for entry in entries}), 17)
        for entry in entries:
            self.assertRegex(entry, r"^[a-f0-9]{64}  0[56]/outputs/[\w/-]+\.(pt|safetensors)$")
