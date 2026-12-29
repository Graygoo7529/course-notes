"""Build paginated course reports from Markdown without touching the experiment lock."""

import base64
import html
import re
import subprocess
from pathlib import Path

import pymupdf
from playwright.sync_api import Page, sync_playwright


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "submission" / "审阅稿"
REPORTS = ("代码阅读报告", "算法实验报告")


def render(
    page: Page,
    name: str,
    *,
    submission: bool = False,
    student_id: str = "学号",
    author: str | None = None,
) -> Path:
    source = (HERE / f"{name}.md").read_text(encoding="utf-8")
    title = source.splitlines()[0].removeprefix("# ")
    headings = re.findall(r"^## (.*)$", source, re.M)
    body = subprocess.run(
        ["pandoc", "-f", "markdown-implicit_figures+tex_math_dollars", "-t", "html5",
         "--math-method=mathml", "--syntax-highlighting=none", "--wrap=none", "--fail-if-warnings"],
        input=source, encoding="utf-8", capture_output=True, check=True,
    ).stdout.replace(">\u0303</mo>", ">\u02dc</mo>")
    first, *sections = re.split(r"(?=^<h2[ >])", body, flags=re.M)
    if len(sections) != len(headings) or len(headings) < 4:
        raise ValueError(f"{name}: each numbered section must occupy one page, at least four required")
    sections[0] = first + sections[0]
    if submission:
        identity = "　".join(
            part for part in (author, None if student_id == "学号" else student_id) if part
        )
        footer = (
            f"机器学习 · 课程期末作业　｜　{html.escape(identity)}"
            if identity
            else "机器学习　｜　课程期末作业"
        )
    else:
        footer = "审阅稿　｜　姓名、学号待填"
    sheets = []
    for i, section in enumerate(sections, 1):
        sheets.append(f"""
        <section class="sheet">
          <header><span>机器学习　/　{name}</span><span>LightGCN　·　NT-SSM</span></header>
          <article>{section}</article>
          <footer><span>{footer}</span><b>{i:02d}　/　{len(sections):02d}</b></footer>
        </section>""")
    document = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
        <title>{html.escape(title)}</title><style>{(HERE / 'print.css').read_text(encoding='utf-8')}</style>
        <body class="{'code' if '代码' in name else 'experiment'}">{''.join(sheets)}</body></html>"""
    # Only embed the local figures referenced by the manuscript, never the whole directory.
    def embed(match: re.Match[str]) -> str:
        data = (HERE / match[1]).read_bytes()
        return 'src="data:image/svg+xml;base64,' + base64.b64encode(data).decode("ascii") + '"'

    document = re.sub(r'src="(figures/[\w-]+\.svg)"', embed, document)
    page.set_content(document, wait_until="load")
    page.evaluate("document.fonts.ready")
    metrics = page.evaluate("""() => {
      if ([...document.images].some(img => !img.naturalWidth)) throw Error("missing figure");
      if (document.querySelector("merror") || document.body.innerText.includes("$$"))
        throw Error("unrendered math");
      return [...document.querySelectorAll('article')].map(a => {
        const box = a.getBoundingClientRect();
        const last = a.lastElementChild.getBoundingClientRect();
        const right = Math.max(...[...a.querySelectorAll('pre,table,math,img,td,th,p')].map(e =>
          e.getBoundingClientRect().right - box.right));
        return [Math.round(box.bottom-last.bottom), Math.ceil(Math.max(right, a.scrollWidth-a.clientWidth))];
      });
    }""")
    print(name, "page clearance [bottom, horizontal overflow] in px:", metrics)
    if any(bottom < 0 or over > 1 for bottom, over in metrics):
        raise ValueError(f"{name}: content outside text area")
    pdf = page.pdf(print_background=True, prefer_css_page_size=True)
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        if len(doc) != len(headings):
            raise ValueError("unexpected pagination")
        for i, heading in enumerate(headings):
            if "".join(heading.split()) not in "".join(doc[i].get_text().split()):
                raise ValueError(f"missing heading on physical page {i+1}: {heading}")
        outline = []
        for i, section in enumerate(re.split(r"^## ", source, flags=re.M)[1:], 1):
            outline.append([1, section.splitlines()[0], i])
            outline.extend([2, sub, i] for sub in re.findall(r"^### (.*)$", section, re.M))
        doc.set_toc(outline)
        subject = f"机器学习 · {name}" + ("" if submission else " · 审阅稿")
        meta = {"title": title, "subject": subject}
        if author:
            meta["author"] = author
        doc.set_metadata(meta)
        directory = OUT.parent if submission else OUT
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{name}_{student_id}.pdf"
        target.write_bytes(doc.tobytes(garbage=3, deflate=True))
        print(target, len(doc), "pages")
        return target


if __name__ == "__main__":
    with sync_playwright() as api:
        browser = api.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page()
        page.emulate_media(media="print")
        for name in REPORTS:
            render(page, name)
        browser.close()
