"""复用 07 的版式和已校对的封面；正文从最新 Markdown 生成，绝不复制旧附录。"""

from pathlib import Path
import re
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from playwright.sync_api import Page
import pymupdf

from layout import ENGINE, PAPER, SOURCE, TITLE

sys.path.insert(0, str(SOURCE))
from scripts import paper, prepare

W = paper.W
FRONT = SOURCE / "local/论文-第六版-含封面审阅稿"


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"原稿已变化，请人工检查：{old}")
    return text.replace(old, new)


def manuscript() -> str:
    text = (SOURCE / "report/报告.md").read_text("utf-8")
    text = replace_once(text, "　　作者：待填写　　学号：待填写", "")
    text = replace_once(text, "主实验由提交副本的 `code/05` 运行。",
                        f"本附录路径以 `{ENGINE}/` 为根。主实验在 `code/05` 运行。")
    text = replace_once(text, "获准随附的自训权重按包根的", "自训权重按工程根目录的")
    return replace_once(text, "图 11 的六组独立文件在 `demo/` 中按测试标识排列。",
                        "图 11 为独立测试图版。演示材料另附公开肖像的矢量示例，不参与计分。")


def evidence_extract(text: str) -> str:
    """verify.py 对照原表及两段逐图统计，不重复附上全文或独立人像文件。"""
    parts = ["# 论文数值核验摘录",
             "以下为交付时的表 5–19 与图 18、23 的统计段落，供 `verify.py` 读取。全文见上一级 `01_课程论文/`。"]
    paragraphs = text.split("\n\n")
    for i, paragraph in enumerate(paragraphs):
        if re.match(r"^\*\*表 (?:[5-9]|1[0-9])　", paragraph):
            parts.extend([paragraph, paragraphs[i+1]])
        elif paragraph.startswith(("我们从表 14 的作品中", "另取早期侧发实验的")):
            parts.append(paragraph)
    if len(parts) != 34:
        raise ValueError("核验摘录缺少表格或统计段落")
    return "\n\n".join(parts) + "\n"


def word_with_cover(body: Path, target: Path) -> None:
    with ZipFile(FRONT.with_suffix(".docx")) as template:
        cover = ET.fromstring(template.read("word/document.xml")).find(W+"body")
    if cover is None:
        raise ValueError("没有 Word 封面")
    end = next(i for i, block in enumerate(cover) if block.find(W+"pPr/"+W+"sectPr") is not None)
    front = list(cover[:end+1])
    if TITLE not in "".join(t.text or "" for n in front for t in n.iter(W+"t")):
        raise ValueError("Word 封面不匹配")
    with ZipFile(body) as source, ZipFile(target, "x") as result:
        for part in source.infolist():
            data = source.read(part)
            if part.filename == "word/document.xml":
                document = ET.fromstring(data)
                content = document.find(W+"body")
                if content is None:
                    raise ValueError("没有 Word 正文")
                content[:0] = front
                data = ET.tostring(document, encoding="utf-8", xml_declaration=True)
            result.writestr(part, data)


def publish(base: Path, scratch: Path, page: Page) -> Path:
    text = manuscript()
    extract = base / ENGINE / "report/报告.md"
    extract.parent.mkdir()
    extract.write_text(evidence_extract(text), encoding="utf-8")
    work = scratch / "report"
    work.mkdir()
    (work / "报告.md").write_text(text, encoding="utf-8")
    prepare.copy(SOURCE / "report/print.css", work / "print.css")
    # 07/report/figures 可能同时存在旧图。仅复制论文引用且已登记的 24 张。
    figures = work / "figures"
    names = re.findall(r"!\[.*?\]\(figures/([\w-]+\.png)\)", text)
    if len(set(names)) != 24:
        raise ValueError("论文图组不完整")
    reviewed = SOURCE / "local/paper-v6"
    entries = {line.split("  ", 1)[1]: line[:64] for line in
               (reviewed / "SHA256SUMS").read_text("utf-8").splitlines()}
    for name in names:
        src = SOURCE / "report/figures" / name
        if prepare.digest(src) != entries[f"report/figures/{name}"]:
            raise ValueError(f"图版已变化，核对后再组装：{name}")
        prepare.copy(src, figures / name)
    (base / PAPER).mkdir()
    paper.export(work, scratch / "body.docx")
    word_with_cover(scratch / "body.docx", base / PAPER / f"{TITLE}.docx")
    paper.export(work, scratch / "body.html")
    page.goto((scratch / "body.html").as_uri())
    page.evaluate("document.fonts.ready")
    if page.evaluate("Array.from(document.images).filter(i => i.naturalWidth).length") != 24:
        raise ValueError("PDF 正文图像未全部加载")
    pdf = page.pdf(format="A4", print_background=True, prefer_css_page_size=True)
    with pymupdf.open(FRONT.with_suffix(".pdf")) as prev, pymupdf.open(stream=pdf, filetype="pdf") as doc:
        doc.insert_pdf(prev, from_page=0, to_page=0, start_at=0)
        doc.set_metadata({"title": text.splitlines()[0][2:], "subject": "深度学习应用 · 课程综合考核"})
        # 以实际排版定位书签，Word 与 PDF 不互相引用页码。
        outline = [[1, "封面", 1]]
        pages = [re.sub(r"\s", "", p.get_text()) for p in doc]
        pos = 1
        for heading in re.findall(r"^## (.+)$", text, re.M):
            key = re.sub(r"\s", "", heading)
            pos = next(i for i in range(pos, len(pages)) if key in pages[i])
            outline.append([1, heading, pos+1])
        doc.set_toc(outline)
        doc.save(base / PAPER / f"{TITLE}.pdf", garbage=3, deflate=True)
    return figures
