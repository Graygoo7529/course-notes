"""对用户润色后的目录作只读检查，不重建清单或改写文档。"""

import argparse
from hashlib import file_digest
from pathlib import Path
import re
import subprocess
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import imageio_ffmpeg
from PIL import Image
import pymupdf

from gallery import STUDIES
from layout import DEMO, EDITS, ENGINE, GUIDE, LICENSE, LICENSE_SHA, LOCAL, MODELS, MOVIE, PAPER, SOURCE, TITLE, VECTOR

SECRET = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
                    r"\b(?:sk-[a-zA-Z0-9_-]{30,}|hf_[a-zA-Z0-9]{30,})\b|"
                    r"https?://[^/\s]+:[^/\s]+@|file:///|[A-Za-z]:[\\/]+Users[\\/]+", re.I)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def inventory(root: Path) -> dict[str, str]:
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if path.is_symlink() or path.is_junction() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"不允许链接：{relative}")
        if path.is_file() and relative.as_posix() != "SHA256SUMS":
            files[relative.as_posix()] = digest(path)
    return files


def write_manifest(path: Path, entries: dict[str, str]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for name, checksum in entries.items():
            stream.write(f"{checksum}  {name}\n")


def check_manifest(project: Path) -> None:
    entries = inventory(project)
    manifest = project / "SHA256SUMS"
    expected = {}
    for line in manifest.read_text("utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        if name in expected:
            raise ValueError(f"清单重复：{name}")
        expected[name] = checksum
    changes = [n for n in sorted(entries.keys() | expected.keys()) if entries.get(n) != expected.get(n)]
    if changes:
        raise ValueError(f"工程增删或修改：{changes}")
    if entries.get("licenses/" + LICENSE) != LICENSE_SHA:
        raise ValueError("适配器许可正文不匹配")
    if entries.get("verify.py") != digest(SOURCE / "scripts/verify.py"):
        raise ValueError("verify.py 与 07 不一致，不执行未知副本")
    weights = {line.split("  ", 1)[1] for line in (project / "weights.sha256").read_text("ascii").splitlines()}
    if len(weights) != 17 or weights != {k.removeprefix("weights/") for k in entries
                                         if k.endswith((".pt", ".safetensors"))}:
        raise ValueError("实交权重与登记的 17 份不一致")
    for name in entries:
        path = project / name
        if (path.name.startswith((".env", "~$")) or
                set(Path(name).parts) & {"__pycache__", ".git", ".venv", "raw", "checkpoints", "studio-code"} or
                path.suffix.lower() in {".pth", ".zip", ".onnx", ".png", ".jpg", ".pdf", ".log", ".mp4", ".pyc"}):
            raise ValueError(f"不应随工程交付：{name}")
        if path.suffix in {".pt", ".safetensors"}:
            continue
        text = path.read_text("utf-8")
        if SECRET.search(text) or (path.suffix == ".html" and re.search(r"data:image/[\w.+-]+;base64,[\w+/]{80}", text)):
            raise ValueError(f"请检查路径、凭据或内嵌图片：{name}")
        if path.suffix == ".md":
            for link in re.findall(r"\]\(([^)]+)\)", text):
                if not link.startswith(("https:", "http:", "#")) and not (path.parent / link).exists():
                    raise ValueError(f"失效链接：{name} → {link}")


def inspect_paper(path: Path) -> bool:
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with ZipFile(path.with_suffix(".docx")) as z:
        body = ET.fromstring(z.read("word/document.xml"))
        word = "".join(t.text or "" for t in body.iter(w+"t"))
        if len(list(body.iter(w+"drawing"))) != 24 or len(list(body.iter(w+"tbl"))) != 21:
            raise ValueError("Word 应有 24 个图版、19 个表格和 2 个封面表格")
        if not list(body.iter("{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath")):
            raise ValueError("Word 缺少可编辑公式")
        if z.testzip() or any(p.startswith(("word/embeddings/", "word/vbaProject")) for p in z.namelist()):
            raise ValueError("请检查 Word 文件完整性和嵌入对象")
    with pymupdf.open(path.with_suffix(".pdf")) as pdf:
        pages = [p.get_text() for p in pdf]
        if any(not t.strip() for t in pages):
            raise ValueError("论文 PDF 有空白页")
        print(f"论文 PDF {len(pdf)} 页；Word 24 图、19 表、含可编辑公式")
    for doc in (word, "".join(pages)):
        normalized = re.sub(r"\s", "", doc)
        for marker in ("复旦大学", "EIE60022.01", TITLE, "创作取舍与AI辅助说明", "S99-00858",
                       "附录C", "图C1", "表19", "图23", "公开肖像的矢量示例"):
            if marker not in normalized:
                raise ValueError(f"请核对论文两种格式：缺少 {marker}")
        if "待填写" in doc or "本初稿" in doc or "demo/" in doc:
            raise ValueError("正文仍含旧稿或旧路径")
    return any(re.search(r"姓名[（(]学号|完成日期：(?:年月日)?(?:面向|$)", re.sub(r"\s", "", t))
               for t in (word, pages[0]))


def audit(base: Path) -> None:
    project = base / ENGINE
    demos = base / DEMO
    paper = base / PAPER / TITLE
    # 比较图册第 3 页为可选择文字的指标表，不含位图。
    pdfs = {base / GUIDE: [5], demos / MODELS: [27, 27, 0]}
    for name, *_ in STUDIES:
        pdfs[demos / EDITS / (name + ".pdf")] = [1]
    vector = demos / VECTOR
    expected = {*pdfs, paper.with_suffix(".pdf"), paper.with_suffix(".docx"), demos / MOVIE}
    expected.update(vector / filename for filename in (
        "01_配准源图.png", "02_生成素描.png", "03_二值线稿.png", "04_矢量线稿.svg", "05_并排对比.png"))
    if base.is_symlink() or base.is_junction() or not base.is_dir():
        raise ValueError("请选择实际交付目录")
    actual = set()
    for p in base.rglob("*"):
        if p.is_symlink() or p.is_junction():
            raise ValueError(f"不允许链接：{p.name}")
        if p.is_file() and not p.is_relative_to(project):
            actual.add(p)
    if expected != actual:
        raise ValueError(f"缺失或多余文件：{[str(p.relative_to(base)) for p in expected ^ actual]}")
    check_manifest(project)
    subprocess.run([sys.executable, "-I", "-B", "verify.py"], cwd=project, check=True)
    pending = inspect_paper(paper)
    for item, image_counts in pdfs.items():
        with pymupdf.open(item) as doc:
            if ([len(p.get_images()) for p in doc] != image_counts
                    or any("仅供课程评阅" not in p.get_text() for p in doc)
                    or (item.name == MODELS and "LPIPS" not in doc[-1].get_text())):
                raise ValueError(f"请复核图册：{item.name}")
    for png in vector.glob("*.png"):
        with Image.open(png) as im:
            im.verify()
    with Image.open(vector / "03_二值线稿.png") as binary:
        if binary.mode != "L" or set(binary.tobytes()) != {0, 255}:
            raise ValueError("二值线稿不是黑白两色")
    svg = ET.parse(vector / "04_矢量线稿.svg")
    if not any(e.get("d") for e in svg.iter("{http://www.w3.org/2000/svg}path")):
        raise ValueError("SVG 中没有真实路径")
    movie = demos / MOVIE
    frames, secs = imageio_ffmpeg.count_frames_and_secs(str(movie))
    metadata = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(movie),
                               "-frames:v", "1", "-f", "null", "-"], capture_output=True, check=True).stderr
    if frames != 4112 or abs(secs - 147.37) > 0.1 or b"Audio:" in metadata or b"1800x1170" not in metadata:
        raise ValueError("录屏时间轴或音轨与审阅版本不符")
    files = [p for p in base.rglob("*") if p.is_file()]
    print(f"演示图版与矢量文件通过；录屏 {secs:.2f} 秒；合计 {len(files)} 文件，"
          f"{sum(p.stat().st_size for p in files)/2**20:.1f} MiB")
    if pending:
        print("待作者填写：封面姓名（学号）及完成日期，Word 和 PDF 均需更新。")
    print("人工确认：两种论文内容同步、附录 B 分工、录屏隐私、人像和权重转交依据。未打包、未上传。")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", help="local/ 下的目录名")
    name = cli.parse_args().name
    if Path(name).name != name or name in ("", ".", ".."):
        cli.error("请只传目录名")
    audit(LOCAL / name)
