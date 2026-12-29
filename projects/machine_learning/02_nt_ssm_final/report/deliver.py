"""Export the code report and a portable, source-only reproduction bundle."""

from shutil import copyfile

from playwright.sync_api import sync_playwright

from report.build import HERE, OUT, render
from scripts.annotate import NOTES
from scripts.prepare import REVISION, ROOT


def attachments() -> None:
    dest = OUT.parent / "附件"
    files = [
        ".python-version", "pyproject.toml", "uv.lock",
        "configs/upstream.txt", "configs/protocol.toml",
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


if __name__ == "__main__":
    with sync_playwright() as api:
        browser = api.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        page.emulate_media(media="print")
        render(page, "代码阅读报告", submission=True)
        browser.close()
    attachments()
