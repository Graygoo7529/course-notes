"""E3 实验共用的资产校验与 64×64 对照图。"""

from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from .stroke_data import SIDE


def verify(path: Path, expected: str) -> None:
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"校验失败：{path}")


def probes(root: Path) -> np.ndarray:
    """只接受 02 文档中两块验证稿；可拟合局部参数，不更新网络。"""
    box = (162, 74, 226, 138)
    verify(root / "allow.png", "6652625152d85ebdb79b2ee7738985085bbb7f2b4475b8e2364d90d6eb72e5ee")
    with Image.open(root / "allow.png") as mask:
        if mask.crop(box).getextrema() != (255, 255):
            raise ValueError("裁块超出允许区")
    patches = []
    for i, expected in enumerate((
        "490c5d8b6471d74d800a5535d8e34279eb05f6eb240c877111914015ebb1b883",
        "92af4f9d582ae86b73a3fbd503a830ae43aa20564b5198924c1ccd09c4e71e00",
    )):
        path = root / f"curl{i}.png"
        verify(path, expected)
        with Image.open(path) as image:
            patches.append(np.array(image.convert("L").crop(box)))
    return np.stack(patches)


def board(path: Path, rows: np.ndarray) -> None:
    height, width = rows.shape[:2]
    grid = Image.new("L", (width*(SIDE+2)-2, height*(SIDE+2)-2), 200)
    for y, row in enumerate(rows):
        for x, patch in enumerate(row):
            grid.paste(Image.fromarray(patch), (x*(SIDE+2), y*(SIDE+2)))
    grid.resize((grid.width*3, grid.height*3), Image.Resampling.NEAREST).save(path)
