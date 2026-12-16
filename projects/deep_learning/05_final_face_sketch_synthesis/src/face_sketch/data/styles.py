"""从作者原始 ZIP 读取训练稿；保留官方分组，不把增强图当作独立原稿。"""

from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

from PIL import Image, ImageOps


ARCHIVES = {
    "fs2k": ("FS2K.zip", "90cf0bb8fa658ed0e0b21bf82c0a51a67d63973a406d4b511cc87be251748098"),
    "apdrawing": ("APDrawingDB.zip", "41eaf3772b4114f06a7ec209082df3dd900401bb83e510538f02eb38e4b4c27b"),
}
STYLE_KEYS = ("fs2k-0", "fs2k-1", "fs2k-2", "apdrawing")
STYLE_PROMPT = "a black and white hand drawn portrait, expressive strokes, clean white paper background"
STYLE_SIZE = (384, 384)


@dataclass(frozen=True)
class Drawing:
    split: str
    key: str
    style: str
    photo: str
    sketch: str

    def read(self, archive: ZipFile, *, target: bool) -> Image.Image:
        name = self.sketch if target else self.photo
        with Image.open(BytesIO(archive.read(name))) as image:
            if self.style == "apdrawing":
                if image.size != (1024, 512):
                    raise ValueError(f"APDrawing 拼图尺寸不符：{name}")
                x = 512 if target else 0
                image = image.crop((x, 0, x + 512, 512))
            return image.convert("L" if target else "RGB")


def verified_archive(root: Path, dataset: str) -> ZipFile:
    name, expected = ARCHIVES[dataset]
    path = root / name
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"{path} 与已核实的作者存档版本不符")
    return ZipFile(path)


def fs2k_pairs(archive: ZipFile) -> list[Drawing]:
    # photo3 中有大写 .JPG，sketch2 为 PNG。后缀不参与配对。
    files = {}
    for name in archive.namelist():
        path = PurePosixPath(name)
        if path.suffix.lower() not in (".jpg", ".png"):
            continue
        stem = path.with_suffix("").as_posix()
        if stem in files:
            raise ValueError(f"重复图像：{stem}")
        files[stem] = name
    pairs = []
    for split in ("train", "test"):
        for row in json.loads(archive.read(f"FS2K/anno_{split}.json")):
            key, label = row["image_name"], row["style"]
            match = re.fullmatch(r"photo([123])/image(\d+)", key)
            if not match or type(label) is not int or label not in (0, 1, 2):
                raise ValueError(f"无效 FS2K 样本：{key}，style={label}")
            photo = f"FS2K/photo/{key}"
            sketch = f"FS2K/sketch/sketch{match[1]}/sketch{match[2]}"
            if photo not in files or sketch not in files:
                raise ValueError(f"缺图或跨划分重复：{key}")
            pairs.append(Drawing(split, key, f"fs2k-{label}", files.pop(photo), files.pop(sketch)))
    if files:
        raise ValueError(f"存在未匹配的 FS2K 图像：{next(iter(files))}")
    return pairs


def apdrawing_pairs(archive: ZipFile) -> list[Drawing]:
    pairs = []
    seen = set()
    for name in sorted(archive.namelist()):
        match = re.fullmatch(r"APDrawingDB/data/(train|test)/(img_\d+)\.png", name)
        if not match:  # 排除 -r1、-r2、-r3、-s1、-s2
            continue
        split, key = match.groups()
        if key in seen:
            raise ValueError(f"APDrawing 原稿重复：{key}")
        seen.add(key)
        pairs.append(Drawing(split, key, "apdrawing", name, name))
    return pairs


def training_sketches(root: Path, style: str) -> Iterator[tuple[str, Image.Image]]:
    if style not in STYLE_KEYS:
        raise ValueError(f"未知画稿来源：{style}")
    dataset = style.split("-")[0]
    with verified_archive(root, dataset) as archive:
        pairs = fs2k_pairs(archive) if dataset == "fs2k" else apdrawing_pairs(archive)
        for pair in pairs:
            if pair.split == "train" and pair.style == style:
                # 等比缩放，不截断发顶、不对非正方形来源强行拉伸。
                gray = pair.read(archive, target=True)
                square = ImageOps.pad(gray, STYLE_SIZE, method=Image.Resampling.BICUBIC, color=255)
                yield pair.key, square.convert("RGB")
