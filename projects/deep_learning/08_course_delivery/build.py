"""只生成本机待润色目录，拒绝覆盖，不写 ZIP。"""

import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

from audit import audit, inventory, write_manifest
import gallery
from layout import DEMO, ENGINE, LICENSE, LICENSE_SHA, LICENSE_URL, LOCAL, MOVIE, ROOT, SOURCE, VECTOR
from paperwork import prepare, publish
from recording import transcode


def license_file(target: Path, download: bool) -> None:
    cached = LOCAL / LICENSE
    if not cached.exists() and download:
        with urlopen(LICENSE_URL, timeout=30) as response:
            data = response.read()
        if sha256(data).hexdigest() != LICENSE_SHA:
            raise ValueError("下载内容与已核验的许可原文不符")
        with cached.open("xb") as stream:
            stream.write(data)
    if not cached.is_file() or prepare.digest(cached) != LICENSE_SHA:
        raise ValueError("请核对许可缓存，首次获取使用 --download-license")
    prepare.copy(cached, target)


def export_guides(project: Path) -> None:
    # 07 的说明也用于独立排练。保留原文，仅在 08 中追加随附许可的相对链接。
    for file, dest, note in [
        ("数据与预处理.md", "data/README.md", "图像来源与使用范围见[使用说明](../licenses/使用说明.md)。"),
        ("权重与许可.md", "WEIGHTS.md",
         f"六份 LoRA 的[改动与使用条件](licenses/使用说明.md)及[许可全文](licenses/{LICENSE})随包附上。"),
    ]:
        text = (SOURCE / "guides" / file).read_text("utf-8")
        intro, heading, rest = text.partition("\n## ")
        (project / dest).write_text(f"{intro.rstrip()}\n\n{note}\n{heading}{rest}", encoding="utf-8")


def engineering(project: Path, download: bool) -> None:
    # 只取 07 的三项白名单导出；不复制排练目录、完整 HTML 回放或测试人物原图。
    prepare.export_code(project)
    prepare.export_weights(project)
    prepare.export_evidence(project)
    prepare.copy(SOURCE / "scripts/verify.py", project / "verify.py")
    prepare.copy(SOURCE / "weights.sha256", project / "weights.sha256")
    prepare.copy(ROOT / "工程说明.md", project / "README.md")
    prepare.copy(ROOT / "vector_example.py", project / "vector_example.py")
    prepare.copy(ROOT / "使用说明.md", project / "licenses/使用说明.md")
    license_file(project / "licenses" / LICENSE, download)
    export_guides(project)


def prepare_demo(base: Path) -> None:
    demo = base / DEMO
    demo.mkdir()
    movie = LOCAL / "画室.mp4"
    if not movie.exists():
        with TemporaryDirectory(dir=LOCAL) as tmp:
            result = Path(tmp) / "recording.mp4"
            transcode(result)
            result.rename(movie)
    prepare.copy(movie, demo / MOVIE)
    project = base / ENGINE
    app = prepare.PROJECTS["06"]
    photo = ROOT.parent / "04_unet_face_cartoon/data/public/eileen_collins.jpg"
    subprocess.run([
        "uv", "run", "--locked", "--extra", "media", "--extra", "api", "python", "-B",
        str(project / "vector_example.py"), str(project), str(photo),
        str(app / "checkpoints/yunet/face_detection_yunet_2023mar.onnx"), str(demo / VECTOR),
    ], cwd=app, env={k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}, check=True)


def build(name: str, download: bool = False) -> Path:
    if not re.fullmatch(r"[\w-]{1,32}", name):
        raise ValueError("请使用不含路径分隔符的简短目录名")
    dest = LOCAL / name
    if dest.exists() or dest.is_symlink():
        raise FileExistsError("不会覆盖现有润色稿，请换新名称")
    LOCAL.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=LOCAL) as temp:
        scratch = Path(temp)
        base = scratch / "交付"
        project = base / ENGINE
        engineering(project, download)
        prepare_demo(base)
        with sync_playwright() as pw, pw.chromium.launch(channel="msedge", headless=True) as browser:
            page = browser.new_page(offline=True, device_scale_factor=2)
            page.emulate_media(media="print")
            figures = publish(base, scratch, page)
            gallery.render(page, base, figures)
        write_manifest(project / "SHA256SUMS", inventory(project))
        audit(base)
        prepare.finish(base, dest)
    return dest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", help="local/ 下未使用的目录名")
    cli.add_argument("--download-license", action="store_true", help="缺缓存时获取固定版本的许可原文")
    cli.add_argument("--local-review", action="store_true", required=True,
                     help="确认在本机准备含人像图版与自训权重的审阅副本，不代表获得外发许可")
    args = cli.parse_args()
    print(build(args.name, args.download_license))
