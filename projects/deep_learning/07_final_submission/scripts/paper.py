"""从论文源生成 A4 单栏审阅稿；只调整 Pandoc 输出的样式和分页，保留原图与公式。"""

import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from scripts.prepare import ROOT

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"


def put(node: ET.Element, tag: str, **attrs: str) -> ET.Element:
    child = node.find(W + tag)
    if child is None:
        child = ET.SubElement(node, W + tag)
    child.attrib.update({W + k: v for k, v in attrs.items()})
    return child


def typeface(node: ET.Element, size: str, heading: bool = False) -> None:
    props = node.find(W + "rPr")
    if props is None:
        props = ET.Element(W + "rPr")
        if node.tag == W + "r":
            node.insert(0, props)
        else:
            node.append(props)
    put(props, "rFonts").attrib.clear()
    put(props, "rFonts", ascii="Times New Roman", hAnsi="Times New Roman",
        eastAsia="黑体" if heading else "宋体")
    put(props, "sz", val=size)
    put(props, "color").attrib.clear()
    put(props, "color", val="111111")
    if heading:
        put(props, "b")


def styles(root: ET.Element) -> None:
    for style in root.findall(W + "style"):
        name = style.get(W + "styleId", "")
        if name in ("Normal", "BodyText", "FirstParagraph", "Compact"):
            typeface(style, "18" if name == "Compact" else "21")
            put(put(style, "pPr"), "spacing", before="42", after="42", line="275", lineRule="auto")
        elif name in ("Heading1", "Heading2", "Heading3"):
            typeface(style, {"Heading1": "34", "Heading2": "28", "Heading3": "24"}[name], True)
            put(put(style, "pPr"), "spacing", before="130", after="70")
        elif name in ("Hyperlink", "VerbatimChar"):
            typeface(style, "18")


def table_layout(table: ET.Element) -> None:
    borders = put(put(table, "tblPr"), "tblBorders")
    for edge in ("top", "bottom"):
        put(borders, edge, val="single", sz="10", color="111111")
    rows = table.findall(W + "tr")
    columns = table.findall(W + "tblGrid/" + W + "gridCol")
    # Pandoc 默认均分列宽。数值较短时留出更宽的第一列给方法名。
    first = {3: 33, 4: 32, 5: 27, 6: 23, 7: 22, 8: 19}.get(len(columns), 30)
    widths = [first] + [(100-first)/(len(columns)-1)]*(len(columns)-1)
    for col, pct in zip(columns, widths, strict=True):
        col.set(W + "w", str(round(94*pct)))
    for i, row in enumerate(rows):
        put(put(row, "trPr"), "cantSplit")
        for j, cell in enumerate(row.findall(W + "tc")):
            put(put(cell, "tcPr"), "tcW", type="pct", w=str(round(50*widths[j])))
            if not i:
                edge = put(put(cell, "tcPr"), "tcBorders")
                put(edge, "bottom", val="single", sz="5", color="111111")
            for para in cell.findall(W + "p"):
                props = put(para, "pPr")
                if i < len(rows)-1:
                    put(props, "keepNext")
                if j:
                    put(props, "jc", val="center")


def layout(doc: ET.Element) -> None:
    body = doc.find(W + "body")
    if body is None:
        raise ValueError("缺少 DOCX 正文")
    section = put(body, "sectPr")
    put(section, "pgSz", w="11906", h="16838")
    put(section, "pgMar", top="1140", bottom="1140", left="1253", right="1253",
        header="600", footer="600", gutter="0")
    for table in body.findall(W + "tbl"):
        table_layout(table)
    for i, para in enumerate(body.findall(W + "p")):
        props = put(para, "pPr")
        text = "".join(el.text or "" for el in para.iter(W+"t"))
        if i in (0, 1):
            put(props, "jc", val="center")
        # A、B 共页，避免作者说明单独占页；录屏图版 C 另起一页。
        if text.startswith(("附录 A　", "附录 C　")):
            put(props, "pageBreakBefore")
        if para.find(".//" + W + "drawing") is not None:
            put(props, "jc", val="center")
            put(props, "keepNext")
            put(props, "spacing", before="100", after="30", line="240", lineRule="auto")
        elif re.match(r"^[图表] [A-Z]?\d+　", text) or re.match(r"^\[\d+\]", text):
            put(props, "keepLines")
            if text.startswith("表"):
                put(props, "keepNext")
            put(props, "spacing", before="70", after="70", line="255", lineRule="auto")
            for run in para.findall(W + "r"):
                typeface(run, "18")
        elif para.find(M + "oMathPara") is not None:
            put(props, "keepLines")


def export(report: Path, output: Path) -> None:
    if output.suffix not in (".docx", ".html") or output.exists():
        raise ValueError("请另选未使用的 .docx 或 .html 文件名")
    if output.suffix == ".html":
        subprocess.run(["pandoc", "报告.md", "-f", "markdown-implicit_figures", "-t", "html5",
                        "--math-method=mathml", "--css=print.css", "--embed-resources", "--standalone",
                        "-V", "lang=zh-CN", "-M", "pagetitle=面向连续编辑的人脸素描生成",
                        "--fail-if-warnings", "-o", str(output)], cwd=report, check=True)
        return
    with TemporaryDirectory() as tmp:
        raw = Path(tmp).resolve() / "raw.docx"
        subprocess.run(["pandoc", "报告.md", "-f", "markdown-implicit_figures", "-t", "docx",
                        "--fail-if-warnings", "-o", str(raw)], cwd=report, check=True)
        with ZipFile(raw) as source, ZipFile(output, "x") as target:
            for part in source.infolist():
                data = source.read(part)
                if part.filename in ("word/document.xml", "word/styles.xml"):
                    node = ET.fromstring(data)
                    if part.filename == "word/styles.xml":
                        styles(node)
                    else:
                        layout(node)
                    data = ET.tostring(node, encoding="utf-8", xml_declaration=True)
                target.writestr(part, data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", help="local/ 下的审阅稿名称，含 .docx 或 .html 后缀")
    name = cli.parse_args().name
    if Path(name).name != name:
        cli.error("请只提供文件名")
    export(ROOT / "report", ROOT / "local" / name)
