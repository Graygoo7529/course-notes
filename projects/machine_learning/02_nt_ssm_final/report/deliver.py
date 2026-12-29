"""Export both reports and zip only the files produced for submission."""

import argparse
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile

from playwright.sync_api import sync_playwright

from report.build import HERE, OUT, REPORTS, render
from scripts.annotate import NOTES
from scripts.figures import matched_candidates
from scripts.prepare import REVISION, ROOT


def attachments() -> list[Path]:
    dest = OUT.parent / "附件"
    files = [
        ".python-version", "pyproject.toml", "uv.lock",
        "configs/upstream.txt", "configs/protocol.toml",
        "report/figures/04-matched.svg",
        "src/lightgcn.py", "src/dataset.py", "tests/test_protocol.py", "tests/test_upstream.py",
        "scripts/prepare.py", "scripts/annotate.py", "scripts/e0.py", "scripts/experiment.py",
        "scripts/reference.py", "scripts/replay.py", "scripts/summarize.py", "scripts/figures.py",
        "results/e0.json", "results/e0-trace.json", "results/manifest.json", "results/counts.csv",
        "results/screen.csv", "results/confirm.csv", "results/summary.csv", "results/paired.csv",
        "results/curves.csv", "results/ml-1m-fixed-run-sh.csv", "results/replay-lastfm.csv",
        "results/replay-ml-1m.csv", "results/replay-ml-1m-fixed.csv",
    ]
    for name in files:
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        copyfile(ROOT / name, dest / name)
    copyfile(HERE / "附件说明.md", dest / "README.md")
    lines = ["# 核心源码注释", "", f"原始版本：`{REVISION}`。点击行号可查看对应源码。"]
    for path, notes in NOTES.items():
        url = f"https://github.com/geon0325/NT-SSM/blob/{REVISION}/{path}"
        lines.extend(["", f"## {path}"])
        for number, text in notes.items():
            lines.extend(["", f"- [L{number}]({url}#L{number})　{text}"])
    (dest / "核心源码注释.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(dest, len(files) + 2, "files exported")
    return [dest / name for name in [*files, "README.md", "核心源码注释.md"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-id", help="本地生成文件名用的数字学号，省略时保留“学号”占位")
    args = parser.parse_args()
    if args.student_id is not None and not (args.student_id.isascii() and args.student_id.isdigit()):
        parser.error("--student-id 仅接受数字")
    student_id = args.student_id or "学号"
    matched_candidates()
    with sync_playwright() as api:
        browser = api.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        page.emulate_media(media="print")
        reports = [render(page, name, submission=True, student_id=student_id) for name in REPORTS]
        browser.close()
    paths = reports + attachments()
    target = OUT.parent / f"机器学习期末作业_{student_id}.zip"
    with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(OUT.parent))
    print(target, len(paths), "files")
